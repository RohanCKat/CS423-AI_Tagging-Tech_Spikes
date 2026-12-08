import pytesseract, jiwer, cv2, time
#bruh, it cant find it
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from PIL import Image
from pytesseract import Output
import matplotlib.pyplot as plt
import numpy as np
from paddleocr import PaddleOCR, TextRecognition

def paddle_ocr(IMG_LIST):
	#paddle_engine = PaddleOCR(use_textline_orientation=True, lang="en", enable_mkldnn=False) 
	rec_engine = TextRecognition(model_name="PP-OCRv6_medium_rec", enable_mkldnn=False)
	original = time.time()
	for img in IMG_LIST:
		results = rec_engine.predict(img)
		lines = []	
		for res in results:
			if "rec_text" in res:
				lines.append(res["rec_text"])
			print(res)
			print(res["rec_score"])
		print(lines)
	print(time.time() - original)



def tesseract_ocr(IMG_LIST):
	txt_list = []
	original = time.time()
	for img_path in IMG_LIST:
		#Stolen from website
		image = cv2.imread(img_path)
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
	img_paths = ["IMG/lines/0001-1-1.jpg","IMG/lines/0002-1-1.jpg","IMG/lines/0003-1-1.jpg", "IMG/lines/0004-1-1.jpg", "IMG/lines/0005-1-1.jpg"]
	
	paddle_ocr(img_paths)
	return
	tess_hypo = tesseract_ocr(img_paths)
	truth = [
				"Lines, Triangles, Squares, Pentagons, Hexagons, and other\n",
				"Lines, Triangles, Squares, Pentagons, Hexagons, and other\n",
				"Squares, Pentagons, Hexagons, and other figures, instead of\n",
				"Lines, Triangles, Squares, Pentagons, Hexagons, and\n",
				"straight Lines, Triangles, Squares, Pentagons\n"
			]
	img_label = ["img1", "img2", "img3", "img4", "img5", "base"]
	for i in range(0, 5):
		char_error_pre = jiwer.cer(hypo_p[i], truth[i])
		print("Hypothetical Preprocessed:",hypo_p[i], "Truth:", truth[i])
		print("Hypothetical Raw:",hypo_r[i], "Truth:", truth[i])
		char_errors_pre.append(char_error_pre)
		char_errors_raw.append(char_error_raw)
	
	#MatPlotLib stuff 
	char_errors_pre.append(0.2)
	fig, ax = plt.subplots(layout='constrained')
	res = ax.grouped_bar([char_errors_raw, char_errors_pre], tick_labels=img_label, group_spacing=1)
	ax.legend(["Raw Image", "Preprocessed Image"])
	ax.set_ylabel("Error Rate")
	ax.set_title("Character Error rate")
	plt.show()
if __name__ == "__main__":
	main()

