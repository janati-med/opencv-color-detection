import cv2
import numpy as np

class RealtimeColorDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Farbbereiche
        self.colors = {
            'rot': ([0, 120, 70], [10, 255, 255], (0, 0, 255)),
            'grün': ([36, 50, 70], [89, 255, 255], (0, 255, 0)),
            'blau': ([90, 50, 70], [128, 255, 255], (255, 0, 0)),
            'gelb': ([20, 100, 100], [30, 255, 255], (0, 255, 255))
        }
        
        self.active_colors = ['rot', 'grün', 'blau']
        
    def create_trackbars(self):
        """Erstellt Trackbars zum Einstellen der Farbbereiche"""
        cv2.namedWindow('Trackbars')
        
        # Initialwerte (für Rot)
        cv2.createTrackbar('Hue Min', 'Trackbars', 0, 179, lambda x: None)
        cv2.createTrackbar('Hue Max', 'Trackbars', 10, 179, lambda x: None)
        cv2.createTrackbar('Sat Min', 'Trackbars', 120, 255, lambda x: None)
        cv2.createTrackbar('Sat Max', 'Trackbars', 255, 255, lambda x: None)
        cv2.createTrackbar('Val Min', 'Trackbars', 70, 255, lambda x: None)
        cv2.createTrackbar('Val Max', 'Trackbars', 255, 255, lambda x: None)
    
    def get_trackbar_values(self):
        """Liest die aktuellen Trackbar-Werte"""
        h_min = cv2.getTrackbarPos('Hue Min', 'Trackbars')
        h_max = cv2.getTrackbarPos('Hue Max', 'Trackbars')
        s_min = cv2.getTrackbarPos('Sat Min', 'Trackbars')
        s_max = cv2.getTrackbarPos('Sat Max', 'Trackbars')
        v_min = cv2.getTrackbarPos('Val Min', 'Trackbars')
        v_max = cv2.getTrackbarPos('Val Max', 'Trackbars')
        
        return [h_min, s_min, v_min], [h_max, s_max, v_max]
    
    def run(self):
        print("Echtzeit-Farbdetektion gestartet.")
        print("Drücken Sie 'q' zum Beenden.")
        print("Drücken Sie 't' für Trackbar-Modus.")
        print("Drücken Sie 1-4 um Farben ein/auszuschalten.")
        
        trackbar_mode = False
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Bild spiegeln für natürlichere Ansicht
            frame = cv2.flip(frame, 1)
            original = frame.copy()
            
            # Zu HSV konvertieren
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            if trackbar_mode:
                # Trackbar-Modus
                lower, upper = self.get_trackbar_values()
                mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
                
                # Konturen finden
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area > 500:
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(original, (x, y), (x+w, y+h), (0, 255, 255), 2)
                
                # Maske als Overlay anzeigen
                mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                result = cv2.addWeighted(original, 0.7, mask_colored, 0.3, 0)
                
                cv2.imshow('Trackbar Mode', result)
                cv2.imshow('Mask', mask)
            else:
                # Normaler Modus mit vordefinierten Farben
                combined_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                
                for color_name in self.active_colors:
                    if color_name in self.colors:
                        lower, upper, bgr_color = self.colors[color_name]
                        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
                        
                        # Rauschen entfernen
                        mask = self.clean_mask(mask)
                        combined_mask = cv2.bitwise_or(combined_mask, mask)
                        
                        # Konturen finden
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for contour in contours:
                            area = cv2.contourArea(contour)
                            if area > 500:
                                x, y, w, h = cv2.boundingRect(contour)
                                
                                # Mittelpunkt berechnen
                                M = cv2.moments(contour)
                                if M["m00"] != 0:
                                    cx = int(M["m10"] / M["m00"])
                                    cy = int(M["m01"] / M["m00"])
                                    
                                    # Rechteck und Text zeichnen
                                    cv2.rectangle(original, (x, y), (x+w, y+h), bgr_color, 2)
                                    cv2.putText(original, color_name, (cx-20, cy),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr_color, 2)
                                    cv2.circle(original, (cx, cy), 5, bgr_color, -1)
                
                # Maske als Overlay
                mask_colored = cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR)
                result = cv2.addWeighted(original, 0.7, mask_colored, 0.3, 0)
                
                # Aktivierte Farben anzeigen
                status_text = f"Aktiv: {', '.join(self.active_colors)}"
                cv2.putText(result, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow('Echtzeit Farbdetektion', result)
            
            # Tastatureingaben verarbeiten
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('t'):
                trackbar_mode = not trackbar_mode
                if trackbar_mode:
                    self.create_trackbars()
                    cv2.destroyWindow('Echtzeit Farbdetektion')
                else:
                    cv2.destroyWindow('Trackbars')
                    cv2.destroyWindow('Mask')
                    cv2.destroyWindow('Trackbar Mode')
            elif key == ord('1'):
                self.toggle_color('rot')
            elif key == ord('2'):
                self.toggle_color('grün')
            elif key == ord('3'):
                self.toggle_color('blau')
            elif key == ord('4'):
                self.toggle_color('gelb')
        
        self.cap.release()
        cv2.destroyAllWindows()
    
    def toggle_color(self, color_name):
        """Schaltet eine Farbe ein/aus"""
        if color_name in self.active_colors:
            self.active_colors.remove(color_name)
            print(f"{color_name} deaktiviert")
        else:
            self.active_colors.append(color_name)
            print(f"{color_name} aktiviert")
    
    def clean_mask(self, mask):
        """Maske säubern"""
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask

def main():
    detector = RealtimeColorDetector()
    detector.run()

if __name__ == "__main__":
    main()