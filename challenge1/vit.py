
from timm.models.vision_transformer import VisionTransformer
from experiment_update1 import run, parser


#create Vision Transformer
def make_vit(embed_dim=128):

    model = VisionTransformer(
        img_size=32,
        patch_size=4,
        in_chans=3,
        num_classes=2,
        embed_dim=embed_dim,
        depth=3,
        num_heads=4,
        mlp_ratio=2.0,
        qkv_bias=True,
        proj_drop_rate=0.1,
        pos_drop_rate=0.1
    )

    return model


#run experiment with ViT
if __name__ == "__main__":

    config = parser()
    config.add_argument("--embed-dim", type=int, default=128)

    args = config.parse_args()

    args.method = f"vit_embed{args.embed_dim}"

    run(args, model_factory=lambda: make_vit(args.embed_dim))
