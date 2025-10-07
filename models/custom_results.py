
class CustomBox():
    def __init__(self, image_decoded_prediction):
        self.xyxy = image_decoded_prediction[:4].unsqueeze(0)

class CustomAllConf():
    def __init__(self, image_decoded_predictions, num_classes):
        self.data = [image_decoded_prediction[-num_classes:] for image_decoded_prediction in image_decoded_predictions]
        
class CustomResult():
    def __init__(self, image_decoded_predictions, num_classes):
        if image_decoded_predictions is None:
            image_decoded_predictions = []
        self.boxes = [
            CustomBox(image_decoded_prediction)
            for image_decoded_prediction in image_decoded_predictions
            ]
        self.all_confs = CustomAllConf(image_decoded_predictions, num_classes)
