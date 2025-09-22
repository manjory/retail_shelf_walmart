import torch, numpy as np
from PIL import Image, ImageOps
import torchvision.transforms as T
import torchvision
import time

def load_image(pil_img, size=(224,224)):
    t = T.Compose([T.Resize(size), T.ToTensor(),
                   T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    return t(pil_img)

def enforce_max_words(caption, max_words=12):
    words = caption.strip().split()
    if len(words) <= max_words:
        return caption
    return ' '.join(words[:max_words])

def is_blurry(pil_img, thresh=100.0):
    gray = pil_img.convert('L')
    arr = np.asarray(gray).astype(np.float32)
    gy, gx = np.gradient(arr)
    mag = gx**2 + gy**2
    return mag.var() < thresh

COCO_TO_RETAIL = {
    'bottle': 'bottles', 'cup': 'cups', 'banana': 'bananas', 'apple': 'apples',
    'orange':'oranges','sandwich':'sandwiches','pizza':'pizza','cake':'cakes',
    'bowl':'bowls','chair':'chairs','couch':'couches','potted plant':'plants',
    'tv':'tv','laptop':'laptops','cell phone':'phones','book':'books',
    'clock':'clocks','vase':'vases','handbag':'bags','refrigerator':'fridge'
}

class HeuristicCaptioner:
    def __init__(self, device='cpu', conf_thresh=0.5):
        self.device = device
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True).to(device)
        self.model.eval()
        self.coco_idx_to_name = {i:n for i,n in enumerate([
            '__background__', 'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
            'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep',
            'cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee',
            'skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
            'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli',
            'carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet',
            'tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator',
            'book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
        ])}

    @torch.no_grad()
    def predict(self, pil_img):
        img_tensor = T.ToTensor()(pil_img).to(self.device)
        outputs = self.model([img_tensor])[0]
        return outputs

    def generate_caption(self, pil_img):
        blur = is_blurry(pil_img)
        outputs = self.predict(pil_img)
        boxes = outputs['boxes'].cpu().numpy()
        scores = outputs['scores'].cpu().numpy()
        labels = outputs['labels'].cpu().numpy()
        keep = scores >= 0.5
        boxes = boxes[keep]; labels = labels[keep]

        img_w, img_h = pil_img.size
        total_area = img_w*img_h
        det_area = 0.0
        counter = {}
        ys = []
        for box, lab in zip(boxes, labels):
            x1,y1,x2,y2 = box
            det_area += max(0,(x2-x1))*max(0,(y2-y1))
            name = self.coco_idx_to_name.get(int(lab), 'obj')
            retail_name = COCO_TO_RETAIL.get(name, name + 's')
            counter[retail_name] = counter.get(retail_name, 0) + 1
            ys.append((y1+y2)/2.0/img_h)
        occ = det_area / float(max(1,total_area))

        if occ < 0.03 or len(counter)==0:
            stock_level = 'shelf empty'
        elif occ < 0.12:
            stock_level = 'shelf nearly empty'
        elif occ < 0.28:
            stock_level = 'shelf half-empty'
        elif occ < 0.45:
            stock_level = 'shelf partially stocked'
        else:
            stock_level = 'shelf full'

        main_product = None
        if counter:
            main_product = max(counter.items(), key=lambda x: x[1])[0]

        partial = False
        if len(ys)>0:
            mean_y = sum(ys)/len(ys)
            if mean_y < 0.25 or mean_y > 0.75:
                partial = True

        if blur:
            caption = "Blurry image, please retake"
        else:
            if not main_product:
                caption = stock_level
            else:
                if 'empty' in stock_level or 'nearly' in stock_level:
                    caption = f"{stock_level}, missing {main_product}"
                elif stock_level == 'shelf partially stocked' and partial:
                    caption = f"{stock_level}, {main_product} on one side"
                else:
                    caption = f"{stock_level}, many {main_product}" if 'full' in stock_level else f"{stock_level}, {main_product}"

        return caption, {'occ':occ, 'counts':counter}
