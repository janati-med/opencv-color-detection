import cv2
import numpy as np

class ColorPicker:
    def __init__(self, image_path):
        self.image = cv2.imread(image_path)
        if self.image is None:
            print(f"Fehler: Bild {image_path} konnte nicht geladen werden.")
            return
        
        self.hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        self.clone = self.image.copy()
        self.selected_colors = []
        
        cv2.namedWindow('Color Picker')
        cv2.setMouseCallback('Color Picker', self.mouse_callback)
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Farbwert an der Position abrufen
            bgr = self.image[y, x]
            hsv = self.hsv[y, x]
            
            print(f"\nPosition: ({x}, {y})")
            print(f"BGR: {bgr}")
            print(f"HSV: {hsv}")
            
            # HSV-Bereich für ähnliche Farben definieren
            hue_tolerance = 10
            sat_tolerance = 40
            val_tolerance = 40
            
            lower_hsv = np.array([
                max(0, hsv[0] - hue_tolerance),
                max(0, hsv[1] - sat_tolerance),
                max(0, hsv[2] - val_tolerance)
            ])
            
            upper_hsv = np.array([
                min(180, hsv[0] + hue_tolerance),
                min(255, hsv[1] + sat_tolerance),
                min(255, hsv[2] + val_tolerance)
            ])
            
            # Maske für die ausgewählte Farbe
            mask = cv2.inRange(self.hsv, lower_hsv, upper_hsv)
            
            # Konturen finden und markieren
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 100:
                    x2, y2, w, h = cv2.boundingRect(contour)
                    cv2.rectangle(self.clone, (x2, y2), (x2+w, y2+h), (0, 255, 255), 2)
            
            # Ausgewählten Punkt markieren
            cv2.circle(self.clone, (x, y), 5, (0, 0, 255), -1)
            
            # Farbinformationen speichern
            color_info = {
                'position': (x, y),
                'bgr': bgr.tolist(),
                'hsv': hsv.tolist(),
                'lower_hsv': lower_hsv.tolist(),
                'upper_hsv': upper_hsv.tolist()
            }
            self.selected_colors.append(color_info)
            
            print(f"HSV-Bereich für diese Farbe:")
            print(f"  Untere Grenze: {lower_hsv}")
            print(f"  Obere Grenze: {upper_hsv}")
            
            # Maske anzeigen
            mask_display = cv2.bitwise_and(self.image, self.image, mask=mask)
            cv2.imshow('Mask', mask_display)
            
    def run(self):
        print("Klicken Sie auf Farben im Bild. Drücken Sie 's' zum Speichern, 'q' zum Beenden.")
        
        while True:
            cv2.imshow('Color Picker', self.clone)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):
                self.save_colors()
            elif key == ord('q'):
                break
            elif key == ord('r'):
                self.clone = self.image.copy()
                print("Markierungen zurückgesetzt.")
        
        cv2.destroyAllWindows()
    
    def save_colors(self):
        if self.selected_colors:
            print("\nGespeicherte Farben:")
            for i, color in enumerate(self.selected_colors):
                print(f"\nFarbe {i+1}:")
                print(f"  Position: {color['position']}")
                print(f"  BGR: {color['bgr']}")
                print(f"  HSV: {color['hsv']}")
                print(f"  HSV-Bereich: {color['lower_hsv']} - {color['upper_hsv']}")

def main(image_path):
    picker = ColorPicker(image_path)
    if picker.image is not None:
        picker.run()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Bitte geben Sie einen Bildpfad an.")