import cv2
from PIL import Image

# Image 20 corresponds to the image with name "20.jpg" in the conversation
# Let's crop image 20.jpg 1:1 focused on the face.
img_path = 'marcy/10.png'
img = Image.open(img_path)
width, height = img.size

# Face center is around the upper-middle section of image 20
# Let's find crop coordinates for 1:1 square ratio around the face
# Width is smaller, let's take a square bounded by face height
crop_size = min(width, height)
# Center around top-middle (face region)
left = (width - crop_size) // 2
top = 0  # top aligned to capture head and shoulders/face in square
right = left + crop_size
bottom = top + crop_size

cropped_img = img.crop((left, top, right, bottom))
cropped_img.save('marcy/10_cropped_face.png')
print(f"Original size: {width}x{height}, Cropped size: {cropped_img.size}")
