import os
import io
import torch
from PIL import Image, ImageDraw
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from diffusers import StableDiffusionInpaintPipeline

BOT_TOKEN = os.environ["BOT_TOKEN"]

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
    torch_dtype=dtype,
    safety_checker=None,
)
pipe = pipe.to(device)
if device == "cuda":
    pipe.enable_attention_slicing()

PROMPT = "photo of a woman, natural skin, same pose, same lighting"
NEGATIVE_PROMPT = "clothes, dress, fabric, text, watermark"


def make_mask(size):
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(
        [int(w * 0.15), int(h * 0.25), int(w * 0.85), int(h * 0.95)],
        fill=255,
    )
    return mask


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("ছবি পাঠান।")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("প্রসেস হচ্ছে...")
    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
        data = await file.download_as_bytearray()
        img = Image.open(io.BytesIO(bytes(data))).convert("RGB")

        orig_w, orig_h = img.size
        target = 512
        scale = target / max(orig_w, orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        new_w -= new_w % 8
        new_h -= new_h % 8
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        mask = make_mask((new_w, new_h))

        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=img_resized,
            mask_image=mask,
            height=new_h,
            width=new_w,
            num_inference_steps=30,
            guidance_scale=7.5,
        ).images[0]

        result = result.resize((orig_w, orig_h), Image.LANCZOS)
        out = io.BytesIO()
        result.save(out, format="PNG")
        out.seek(0)
        await update.message.reply_photo(photo=out)
    except Exception as e:
        await update.message.reply_text(f"Error: {e}")
    finally:
        try:
            await msg.delete()
        except Exception:
            pass


def main():
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.run_polling()


if __name__ == "__main__":
    main()