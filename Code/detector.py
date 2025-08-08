import cv2
import time
import os
import signal
import pygame
from datetime import datetime
from deployment import DrowsinessSystem


class DrowsinessDetector:
    def __init__(self):
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.shutdown_requested = False

        self.output_dir = "sleep_frames"
        os.makedirs(self.output_dir, exist_ok=True)
        signal.signal(signal.SIGINT, self.signal_handler)

        pygame.mixer.init()
        self.alarm_start_time = None
        self.alarm_path = os.path.abspath("alarm.wav")
        self.alarm_channel = None
        self.alarm_loaded = pygame.mixer.Sound(self.alarm_path)
        self.alarm_loaded.set_volume(1.0)

    def signal_handler(self, sig, frame):
        print("\nShutdown requested...")
        self.shutdown_requested = True

    def play_alarm(self):
        if not self.alarm_channel or not self.alarm_channel.get_busy():
            print("[ALARM] Playing now")
            self.alarm_channel = self.alarm_loaded.play(-1)

    def stop_alarm(self):
        if self.alarm_channel and self.alarm_channel.get_busy():
            self.alarm_channel.stop()

    def run(self):
        system = DrowsinessSystem("best_model_resnet50.pth")
        cap = cv2.VideoCapture(0)

        try:
            while not self.shutdown_requested:
                ret, frame = cap.read()
                if not ret:
                    break

                self.frame_count += 1
                frame_start = time.time()
                result = system.predict(frame)

                if result['status'] != 'no_face':
                    features = result['features']
                    for (x, y) in features['landmarks']:
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                    color = (0, 255, 0) if result['status'] == 'alert' else (
                        0, 0, 255)
                    cv2.putText(
                        frame, f"{result['status']} ({result['confidence']:.2f})", (10, 30), self.font, 0.7, color, 2)

                    if result['status'] == "microsleep":
                        if not self.alarm_channel or not self.alarm_channel.get_busy():
                            self.play_alarm()
                            self.alarm_start_time = time.time()

                        elif self.alarm_start_time and (time.time() - self.alarm_start_time > 3):
                            self.stop_alarm()
                            self.alarm_start_time = None

                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        cv2.imwrite(
                            f"{self.output_dir}/sleep_{timestamp}_{self.frame_count}.jpg", frame)

                    elif result['status'] == "alert":
                        self.stop_alarm()
                        self.alarm_start_time = None

                frame_time = time.time() - frame_start
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / frame_time)

                cv2.putText(
                    frame, f"FPS: {self.fps:.1f}", (10, 60), self.font, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Frame: {self.frame_count}",
                            (10, 90), self.font, 0.7, (255, 255, 255), 2)

                cv2.imshow("Drowsiness Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            self.cleanup(cap)

    def cleanup(self, cap):
        cap.release()
        cv2.destroyAllWindows()
        self.stop_alarm()

        total_time = time.time() - self.start_time
        avg_fps = self.frame_count / total_time if total_time > 0 else 0

        print("\n=== Performance Summary ===")
        print(f"Total frames processed: {self.frame_count}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Microsleep frames saved: {len(os.listdir(self.output_dir))}")
        print(f"Output directory: {os.path.abspath(self.output_dir)}")


if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()
