"""Pretrained model factories for Challenge 2."""

import timm


VIT_MODEL_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
CONVNEXT_MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"


def vit_linear_probe(pretrained=True):
    model = timm.create_model(
        VIT_MODEL_NAME, pretrained=pretrained, num_classes=2
    )
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    return model


def vit_partial_ft(pretrained=True):
    model = timm.create_model(
        VIT_MODEL_NAME, pretrained=pretrained, num_classes=2
    )
    model.requires_grad_(False)
    model.blocks[-1].requires_grad_(True)
    model.norm.requires_grad_(True)
    model.head.requires_grad_(True)
    return model


def convnext_linear_probe(pretrained=True):
    model = timm.create_model(
        CONVNEXT_MODEL_NAME, pretrained=pretrained, num_classes=2
    )
    model.requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    return model
