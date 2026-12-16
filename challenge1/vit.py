
from timm.models.vision_transformer import VisionTransformer
from experiment import run, parser


# Create the baseline Vision Transformer
def make_vit():

    model = VisionTransformer(
        img_size=32,
        patch_size=4,
        in_chans=3,
        num_classes=2,
        embed_dim=128,
        depth=3,
        num_heads=4,
        mlp_ratio=2.0,
        qkv_bias=True,
        proj_drop_rate=0.1,
        pos_drop_rate=0.1
    )

    return model


# Run the experiment using the ViT
if __name__ == "__main__":

    args = parser().parse_args()

    args.method = "vit"

    run(args, model_factory=make_vit)
