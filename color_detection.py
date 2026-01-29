import cv2
import numpy as np
import argparse
from matplotlib import pyplot as plt

class ColorDetector:
    def __init__(self):
        # Vordefinierte Farbbereiche in HSV
        self.color_ranges = {
            'rot': ([0, 120, 70], [10, 255, 255], (0, 0, 255)),
            'rot2': ([170, 120, 70], [180, 255, 255], (0, 0, 255)),
            'grün': ([36, 50, 70], [89, 255, 255], (0, 255, 0)),
            'blau': ([90, 50, 70], [128, 255, 255], (255, 0, 0)),
            'gelb': ([20, 100, 100], [30, 255, 255], (0, 255, 255)),
            'orange': ([10, 100, 100], [20, 255, 255], (0, 165, 255)),
            'lila': ([129, 50, 70], [158, 255, 255], (255, 0, 255)),
            'rosa': ([140, 50, 150], [170, 255, 255], (255, 192, 203)),
            'braun': ([10, 100, 20], [20, 255, 150], (42, 42, 165)),
            'weiß': ([0, 0, 200], [180, 30, 255], (255, 255, 255)),
            'schwarz': ([0, 0, 0], [180, 255, 50], (0, 0, 0))
        }
        
    def detect_colors(self, image_path, colors_to_detect=None, show_steps=False):
        """Erkennt spezifische Farben in einem Bild"""
        # Bild laden
        image = cv2.imread(image_path)
        if image is None:
            print(f"Fehler: Bild {image_path} konnte nicht geladen werden.")
            return None
        
        original = image.copy()
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Wenn keine spezifischen Farben angegeben, alle erkennen
        if colors_to_detect is None:
            colors_to_detect = self.color_ranges.keys()
        
        # Maske für jede Farbe erstellen
        masks = {}
        detected_colors = []
        
        for color_name in colors_to_detect:
            if color_name in self.color_ranges:
                lower, upper, bgr_color = self.color_ranges[color_name]
                lower = np.array(lower, dtype=np.uint8)
                upper = np.array(upper, dtype=np.uint8)
                
                # Maske erstellen
                mask = cv2.inRange(hsv, lower, upper)
                
                # Rauschen entfernen
                mask = self._clean_mask(mask)
                
                # Konturen finden
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if len(contours) > 0:
                    masks[color_name] = mask
                    detected_colors.append(color_name)
                    
                    # Konturen zeichnen
                    for contour in contours:
                        area = cv2.contourArea(contour)
                        if area > 500:  # Nur größere Bereiche berücksichtigen
                            x, y, w, h = cv2.boundingRect(contour)
                            cv2.rectangle(original, (x, y), (x+w, y+h), bgr_color, 2)
                            cv2.putText(original, color_name, (x, y-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr_color, 2)
        
        if show_steps:
            self._display_results(original, hsv, masks)
        
        return original, detected_colors
    
    def _clean_mask(self, mask):
        """Maske mit morphologischen Operationen säubern"""
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return mask
    
    def _display_results(self, original, hsv, masks):
        """Ergebnisse anzeigen"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original
        axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original mit Erkennung')
        axes[0, 0].axis('off')
        
        # HSV
        axes[0, 1].imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        axes[0, 1].set_title('HSV Bild')
        axes[0, 1].axis('off')
        
        # Kombinierte Maske
        combined_mask = np.zeros_like(masks[list(masks.keys())[0]])
        for mask in masks.values():
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        axes[0, 2].imshow(combined_mask, cmap='gray')
        axes[0, 2].set_title('Kombinierte Maske')
        axes[0, 2].axis('off')
        
        # Einzelne Masken
        for i, (color_name, mask) in enumerate(list(masks.items())[:3]):
            row = 1
            col = i
            axes[row, col].imshow(mask, cmap='gray')
            axes[row, col].set_title(f'{color_name} Maske')
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def get_color_at_pixel(self, image_path, x, y):
        """Gibt den Farbwert an einer bestimmten Position zurück"""
        image = cv2.imread(image_path)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        pixel_bgr = image[y, x]
        pixel_hsv = hsv[y, x]
        
        # BGR zu RGB konvertieren für Anzeige
        pixel_rgb = pixel_bgr[::-1]
        
        print(f"Pixel an Position ({x}, {y}):")
        print(f"  BGR: {pixel_bgr}")
        print(f"  RGB: {pixel_rgb}")
        print(f"  HSV: {pixel_hsv}")
        
        # Welcher vordefinierten Farbe entspricht das?
        for color_name, (lower, upper, _) in self.color_ranges.items():
            if (color_name == 'rot' or color_name == 'rot2'):
                # Besondere Behandlung für Rot (zwei Bereiche)
                if (pixel_hsv[0] >= lower[0] and pixel_hsv[0] <= upper[0] and
                    pixel_hsv[1] >= lower[1] and pixel_hsv[1] <= upper[1] and
                    pixel_hsv[2] >= lower[2] and pixel_hsv[2] <= upper[2]):
                    print(f"  Wahrscheinliche Farbe: {color_name}")
                    break
            else:
                if (pixel_hsv[0] >= lower[0] and pixel_hsv[0] <= upper[0] and
                    pixel_hsv[1] >= lower[1] and pixel_hsv[1] <= upper[1] and
                    pixel_hsv[2] >= lower[2] and pixel_hsv[2] <= upper[2]):
                    print(f"  Wahrscheinliche Farbe: {color_name}")
                    break
        
        # Markierung im Bild
        marked = image.copy()
        cv2.circle(marked, (x, y), 10, (0, 255, 255), 2)
        cv2.putText(marked, f"RGB: {pixel_rgb}", (x+15, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.imshow('Ausgewählter Pixel', marked)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return pixel_bgr, pixel_hsv

def main():
    parser = argparse.ArgumentParser(description='Farbdetektion mit OpenCV')
    parser.add_argument('--image', type=str, default='images/test_colors.jpg',
                       help='Pfad zum Eingabebild')
    parser.add_argument('--colors', nargs='+', default=['rot', 'grün', 'blau'],
                       help='Zu erkennende Farben (z.B. "rot grün blau")')
    parser.add_argument('--show-steps', action='store_true',
                       help='Zeige Zwischenschritte an')
    parser.add_argument('--pick-color', action='store_true',
                       help='Farbauswahl-Modus aktivieren')
    
    args = parser.parse_args()
    
    detector = ColorDetector()
    
    if args.pick_color:
        # Farbauswahl-Tool starten
        import color_picker
        color_picker.main(args.image)
    else:
        # Farbdetektion durchführen
        result, detected = detector.detect_colors(
            args.image, 
            args.colors, 
            args.show_steps
        )
        
        if result is not None:
            print(f"Erkannte Farben: {', '.join(detected)}")
            
            # Ergebnis anzeigen
            cv2.imshow('Farbdetektion Ergebnis', result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # Ergebnis speichern
            output_path = args.image.replace('.jpg', '_detected.jpg')
            cv2.imwrite(output_path, result)
            print(f"Ergebnis gespeichert als: {output_path}")

if __name__ == "__main__":
    main()