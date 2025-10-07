#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# Copyright (c) 2014-2021 Megvii Inc. All rights reserved.

import torch
import torch.nn as nn
import numpy as np
from .post_process import postprocess_prediction
from .custom_results import CustomResult

class YOLOV(nn.Module):
    """
    YOLOX model module. The module list is defined by create_yolov3_modules function.
    The network returns loss values from three YOLO layers during training
    and detection results during test.
    """

    def __init__(self, backbone=None, head=None, num_classes=30):
        super().__init__()
        self.num_classes =num_classes
        self.backbone = backbone
        self.head = head

    def forward(self, x, targets=None,nms_thresh=0.5,lframe=0,gframe=32):
        # fpn output content features of [dark3, dark4, dark5]
        fpn_outs = self.backbone(x)
        if self.training:
            assert targets is not None
            loss, iou_loss, conf_loss, cls_loss, l1_loss,num_fg, \
            loss_refined_cls,\
            loss_refined_iou,\
            loss_refined_obj = self.head(
                fpn_outs, targets, x, lframe=lframe,gframe=gframe
            )
            outputs = {
                "total_loss": loss,
                "iou_loss": iou_loss,
                "l1_loss": l1_loss,
                "conf_loss": conf_loss,
                "cls_loss": cls_loss,
                "num_fg": num_fg,
                "loss_refined_cls":loss_refined_cls,
                "loss_refined_iou":loss_refined_iou,
                "loss_refined_obj":loss_refined_obj
            }
        else:
            #print("EVALUATING")
            outputs = self.head(fpn_outs, targets, x, nms_thresh=nms_thresh, lframe=lframe, gframe=gframe)

        return outputs

    def predict(self, images, conf=0.5, agnostic_nms=True, return_all_scores=True, verbose=True):

        #print("PREDICTS")

        images = torch.from_numpy(np.array(images))
        #print(images.shape)

        if len(images.shape) == 3:
            images = images.unsqueeze(0)
        images = images.permute(0, 3, 1, 2).float()    
        if torch.cuda.is_available():
            images = images.to("cuda") 


        with torch.no_grad():
            result = self(images)
            #print("INFO RESULT", len(result), result[0])
            image_decoded_predictions = postprocess_prediction(result[0].unsqueeze(0), num_classes=self.num_classes, conf_thre=conf, nms_thre=0.45, class_agnostic=agnostic_nms)[0]
        
        if image_decoded_predictions is not None:
            for prediction in image_decoded_predictions:
                x1, y1, x2, y2 = prediction[:4]
                prediction[:4] = torch.tensor([(x2 + x1) / 2, (y2 + y1) / 2, x2 - x1, y2 - y1])

        results = [CustomResult(image_decoded_predictions, self.num_classes)]
        #if verbose:
        return results