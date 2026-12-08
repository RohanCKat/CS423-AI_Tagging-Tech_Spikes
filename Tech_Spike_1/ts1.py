import pytesseract, jiwer, cv2, time
#bruh, it cant find it
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from PIL import Image
from pytesseract import Output
import matplotlib.pyplot as plt
import numpy as np



def raw_to_txt(IMG_LIST):
	txt_list = []
	original = time.time()
	for img in IMG_LIST:
		text = pytesseract.image_to_string(img, config="--psm 7")
		txt_list.append(text)
	diff = time.time() - original
	print(f"Time took: {diff}")
	return txt_list


def img_to_txt(IMG_LIST):
	txt_list = []
	original = time.time()
	for image in IMG_LIST:
		#Stolen from website
		gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
		# Upscale small text to ~300 DPI equivalent
		gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
		# Denoise, then Otsu threshold to pure black/white
		blur = cv2.GaussianBlur(gray, (5, 5), 0)
		_, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
		text = pytesseract.image_to_string(Image.fromarray(binary), config = "--psm 7") #--psm7 is for single line
		txt_list.append(text)
	diff = time.time() - original
	print(f"Time took: {diff}")
	return txt_list
def main():
	#preprossesing stolen from the tesseract website
	image1 = cv2.imread("IMG/lines/0001-1-1.jpg")
	image2 = cv2.imread("IMG/lines/0002-1-1.jpg")
	image3 = cv2.imread("IMG/lines/0003-1-1.jpg")
	image4 = cv2.imread("IMG/lines/0004-1-1.jpg")
	image5 = cv2.imread("IMG/lines/0005-1-1.jpg")
	
	img_list = [image1, image2, image3, image4, image5]
	hypo_p = img_to_txt(img_list)
	hypo_r = raw_to_txt(img_list)
	truth = [
				"Lines, Triangles, Squares, Pentagons, Hexagons, and other\n",
				"Lines, Triangles, Squares, Pentagons, Hexagons, and other\n",
				"Squares, Pentagons, Hexagons, and other figures, instead of\n",
				"Lines, Triangles, Squares, Pentagons, Hexagons, and\n",
				"straight Lines, Triangles, Squares, Pentagons\n"
			]
	char_errors_pre = []
	char_errors_raw = []	
	img_label = ["img1", "img2", "img3", "img4", "img5", "base"]
	for i in range(0, 5):
		char_error_pre = jiwer.cer(hypo_p[i], truth[i])
		char_error_raw = jiwer.cer(hypo_r[i], truth[i])
		print("Hypothetical Preprocessed:",hypo_p[i], "Truth:", truth[i])
		print("Hypothetical Raw:",hypo_r[i], "Truth:", truth[i])
		char_errors_pre.append(char_error_pre)
		char_errors_raw.append(char_error_raw)
	char_errors_pre.append(0.2)
	char_errors_raw.append(0.2)
	fig, ax = plt.subplots(layout='constrained')
	res = ax.grouped_bar([char_errors_raw, char_errors_pre], tick_labels=img_label, group_spacing=1)
	ax.legend(["Raw Image", "Preprocessed Image"])
	ax.set_ylabel("Error Rate")
	ax.set_title("Character Error rate")
	plt.show()
if __name__ == "__main__":
	main()

