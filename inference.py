import hashlib
from pathlib import Path
import torch
from PIL import ImageOps
from torchvision import models
from torchvision.transforms import v2

LABELS=['glass','paper','cardboard','plastic','metal','trash']
CHECKSUM='d8e7eb9aa36233f32315ccfdb8650f22724caf8d729f6c560581ea4ae7a52e3a'
TRANSFORM=v2.Compose([v2.Resize((224,224),interpolation=v2.InterpolationMode.BILINEAR),v2.ToImage(),v2.ToDtype(torch.float32,scale=True),v2.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))])

def load_model(path):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=CHECKSUM:
        raise ValueError('Checksum checkpoint tidak sesuai.')
    torch.set_num_threads(2)
    model=models.resnet50(weights=None)
    model.fc=torch.nn.Linear(model.fc.in_features,6)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().to(memory_format=torch.channels_last)

def prepare(image):
    return TRANSFORM(ImageOps.exif_transpose(image).convert('RGB')).unsqueeze(0).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def predict(model,image):
    probabilities=model(prepare(image)).softmax(dim=1)[0]
    return LABELS[int(probabilities.argmax())],probabilities.tolist()
