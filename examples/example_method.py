from PIL import Image, ImageOps

from editbench import EditResult, register_method


@register_method("example_invert")
class ExampleInvert:
    def __init__(self, config):
        self.amount = float(config["params"].get("amount", 0.25))

    def edit(self, request):
        image = request.image.convert("RGB")
        inverted = ImageOps.invert(image)
        output = Image.blend(image, inverted, self.amount)
        return EditResult(output, steps=0, nfe=0)
