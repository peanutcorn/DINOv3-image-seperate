"""사전학습 백본 생성: ResNet18 (Frozen / 부분 Fine-tuning) 과 DINOv3."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.dataset import NUM_CLASSES

RESNET_FEATURE_SIZE = 512
RESNET_LAYERS = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"}


def build_resnet(frozen=True, layers=("layer4", "fc"), pretrained=True):
    """ResNet18, 공식 전처리, 특징 차원(512)을 반환한다.

    - frozen=True : fc 를 Identity 로 바꿔 512차원 특징 추출기로 사용
    - frozen=False: fc 를 10-클래스 Linear 로 바꾸고 layers 에 적힌 계층만 학습
    """
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights if pretrained else None)
    model.requires_grad_(False)
    if frozen:
        model.fc = nn.Identity()
    else:
        if not set(layers) <= RESNET_LAYERS or "fc" not in layers:
            raise ValueError(
                "finetune_layers must include fc and valid ResNet layer names"
            )
        model.fc = nn.Linear(RESNET_FEATURE_SIZE, NUM_CLASSES)
        for name in layers:
            getattr(model, name).requires_grad_(True)
    return model, weights.transforms(), RESNET_FEATURE_SIZE


def training_mode(model):
    """train 모드로 전환하되, 동결된 BatchNorm 은 eval 로 두어 running 통계를 보존한다."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()


def trainable_parameters(model):
    """학습되는(requires_grad=True) 파라미터 수."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DINOFeatures(nn.Module):
    """DINOv3 의 pooled CLS 특징(pooler_output)만 텐서로 반환하는 래퍼."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)

    def forward(self, pixels):
        return self.backbone(pixel_values=pixels).pooler_output


class DINOTransform:
    """체크포인트의 공식 이미지 processor 를 PIL 이미지 하나에 적용한다."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]

    def __repr__(self):
        # 캐시 키와 결과 기록에 전처리 설정 전체가 남도록 JSON 문자열을 사용
        return self.processor.to_json_string()


def build_dino(model_id, revision="main"):
    """Hugging Face 에서 DINOv3 가중치와 공식 전처리를 불러온다 (접근 승인 필요)."""
    import transformers
    from packaging.version import Version

    if Version(transformers.__version__) < Version("4.56.2"):
        raise RuntimeError(
            "DINOv3 requires transformers>=4.56.2. Install requirements.txt in a new venv."
        )
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(
        model_id, revision=revision, use_fast=True
    )
    backbone = AutoModel.from_pretrained(model_id, revision=revision)
    if backbone.config.model_type != "dinov3_vit":
        raise ValueError("Expected a DINOv3 ViT checkpoint")
    return DINOFeatures(backbone), DINOTransform(processor), backbone.config.hidden_size
