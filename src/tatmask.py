"""Tattoo mask = Grounding DINO boxes for "a tattoo." refined by SAM (Segment Anything) into pixel masks."""
import numpy as np, torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
_m = {}
def models(gd, sam):
    if not _m:
        _m['gp'] = AutoProcessor.from_pretrained(gd); _m['gm'] = AutoModelForZeroShotObjectDetection.from_pretrained(gd, use_safetensors=True).eval()
        _m['sp'] = SamProcessor.from_pretrained(sam); _m['sm'] = SamModel.from_pretrained(sam, use_safetensors=True).eval()
    return _m
def tattoo_mask(im, gd, sam, box_thr=0.2):
    m = models(gd, sam); W, H = im.size
    inp = m['gp'](images=im, text="a tattoo.", return_tensors="pt")
    with torch.no_grad(): out = m['gm'](**inp)
    r = m['gp'].post_process_grounded_object_detection(out, inp.input_ids, threshold=box_thr, text_threshold=0.2, target_sizes=[(H, W)])[0]
    boxes = r['boxes'].tolist(); scores = r['scores'].tolist()
    mask = np.zeros((H, W), np.float32)
    if not boxes: return mask, boxes, scores
    si = m['sp'](im, input_boxes=[boxes], return_tensors="pt")
    with torch.no_grad(): so = m['sm'](**si, multimask_output=True)
    ms = m['sp'].image_processor.post_process_masks(so.pred_masks, si["original_sizes"], si["reshaped_input_sizes"])[0]  # nbox x 3 x H x W
    iou = so.iou_scores[0]  # nbox x 3
    for b in range(len(boxes)):
        # SAM gives three nested candidates; a tattoo is usually the largest confident one (not a single motif inside it)
        areas = ms[b].reshape(3, -1).sum(1).numpy(); q = iou[b].numpy()
        ok = q >= 0.85 * q.max(); k = int(np.argmax(np.where(ok, areas, -1)))
        mask = np.maximum(mask, ms[b, k].numpy().astype(np.float32) * scores[b])
    return mask, boxes, scores
