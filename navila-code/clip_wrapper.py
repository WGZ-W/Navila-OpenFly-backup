import clip


class ClipWrapper:
    def __init__(self, model_name="ViT-B/32"):
        self.model, self.preprocess = clip.load(model_name)
        self.model.eval()

    def encode_text(self, text_list):
        text_tokens = clip.tokenize(text_list)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
        return text_features.numpy()

    def encode_image(self, image):
        image_tensor = self.preprocess(image).unsqueeze(0)
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
        return image_features.numpy()