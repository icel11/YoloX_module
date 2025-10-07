#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

import torch
import torch.nn as nn
import numpy as np

from .yolo_head import YOLOXHead
from .yolo_pafpn import YOLOPAFPN
from .post_process import postprocess_prediction
from .custom_results import CustomResult

class YOLOX(nn.Module):
    """
    YOLOX model module. The module list is defined by create_yolov3_modules function.
    The network returns loss values from three YOLO layers during training
    and detection results during test.
    """

    def __init__(self, backbone=None, head=None, num_classes=30):
        super().__init__()
        if backbone is None:
            backbone = YOLOPAFPN()
        if head is None:
            head = YOLOXHead(80)

        self.backbone = backbone
        self.head = head
        self.num_classes = num_classes

    def forward(self, x, targets=None, memory_embeddings=None, memory_coordinates=None, embedding_loss_weight=1.):
        # fpn output content features of [dark3, dark4, dark5]
        fpn_outs = self.backbone(x)

            
        if self.training:
            assert targets is not None

            if memory_embeddings is not None:
                print("Computes memory loss")
                memory_embeddings_loss = self.get_memory_embeddings_loss(fpn_outs, memory_embeddings, memory_coordinates, targets, 50)
            else:
                memory_embeddings_loss = 0
            
            #print("TRAINING...")

            loss, iou_loss, conf_loss, cls_loss, l1_loss, num_fg = self.head(
                fpn_outs, targets, x
            )
            
            #print("Embedding loss", memory_embeddings_loss * embedding_loss_weight)
            loss += memory_embeddings_loss * embedding_loss_weight

            #print("LOSSES:", loss, iou_loss, conf_loss, cls_loss, l1_loss, memory_embeddings_loss * embedding_loss_weight)
            outputs = {
                "total_loss": loss,
                "iou_loss": iou_loss,
                "l1_loss": l1_loss,
                "conf_loss": conf_loss,
                "cls_loss": cls_loss,
                "embeddings_loss": memory_embeddings_loss * embedding_loss_weight,
                "num_fg": num_fg,
            }
        else:
            outputs = self.head(fpn_outs)

        return outputs


    def get_memory_embeddings_loss(self, fpn_outs, memory_embeddings, memory_coordinates, targets, samples):
        import matplotlib.pyplot as plt
        print("Top", fpn_outs[0].shape)
        print("Mid", fpn_outs[1].shape)
        print("Base", fpn_outs[2].shape)
        # fpn_outs [3][B, X, W, H]
        # memory_embeddings [3][# classes, X, W, H]
        # memory_coordinates [# classes, 2]
        # targets [B, 120, 5]
        huber_loss = nn.HuberLoss()
        memory_embeddings_loss = 0
        for batch in range(len(fpn_outs[0])):
            current_detections_for_sample = targets[batch]
            valid_rows_mask = torch.any(current_detections_for_sample != 0, dim=1)
            actual_detections = current_detections_for_sample[valid_rows_mask]
            for detection_num, detection in enumerate(actual_detections):
                class_id = int(detection[0])  
                # 3 levels (base, mid, top)
                for level in range(3):

                    resolution = 20 * 2 **(2-level)
                    current_xc, current_yc, current_w, current_h = [int((coord/640 * resolution)//1) for coord in detection[1:]]
                    memory_xc, memory_yc = [int((coord * resolution)//1) for coord in memory_coordinates[class_id]]
                    #fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                    #axes[0].imshow(in_images[batch].permute(1, 2, 0).float().cpu()/255.)
                    #axes[1].imshow(memory_images[class_id].permute(1, 2, 0).float().cpu()/255.)
                    for relative_col in range(-current_w//2, current_w//2 + 1):
                        for relative_row in range(-current_h//2, current_h//2 + 1):
                            current_col, current_row = int(current_xc + relative_col), int(current_yc + relative_row)
                            memory_col, memory_row = memory_xc + relative_col, memory_yc + relative_row
                            if 0 <= current_col < resolution and 0 <= current_row < resolution and 0 <= memory_col < resolution and 0 <= memory_row < resolution and torch.rand(1) < min(1., 1/(samples * (resolution/80)**2)):
                                current_embedding = fpn_outs[level][batch][:, current_col, current_row]
                                memory_embedding = memory_embeddings[level][class_id][:, memory_col, memory_row]
                                memory_embeddings_loss += huber_loss(current_embedding, memory_embedding)
                                #axes[0].scatter((current_col+0.5)*640/resolution, (current_row+0.5)*640/resolution, color="red", s=2)
                                #axes[1].scatter((memory_col+0.5)*640/resolution, (memory_row+0.5)*640/resolution, color="red", s=2)
                    #plt.savefig(f"test_{batch}_{detection_num}_{level}.png")
                    #plt.plot()


        return memory_embeddings_loss

    def visualize(self, x, targets, save_prefix="assign_vis_"):
        fpn_outs = self.backbone(x)
        self.head.visualize_assign_result(fpn_outs, targets, x, save_prefix)

    def predict(self, image, conf=0.5, agnostic_nms=True, return_all_scores=True, verbose=True):

        image = np.array(image)
        image = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1, 1).permute(0, 3, 1, 2).float()    
        if torch.cuda.is_available():
            image = image = image.to("cuda") 

        with torch.no_grad():
            image_all_predictions = self(image)
            image_decoded_predictions = postprocess_prediction(image_all_predictions, num_classes=self.num_classes, conf_thre=conf, nms_thre=0.45, class_agnostic=agnostic_nms)[0]
        results = [CustomResult(image_decoded_predictions, self.num_classes)]
        if verbose:
            print("Detected", [self.class_names[torch.argmax(conv_vector)] for conv_vector in results[0].all_confs.data])
        return results