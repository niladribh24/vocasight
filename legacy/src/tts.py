"""
Offline text-to-speech with pyttsx3, run in a background thread so the
server never blocks while speaking.

    speaker = Speaker(rate=160)
    speaker.say("I need water")      # returns immediately
"""
import queue
import threading


class Speaker:
    def __init__(self, rate=160):
        self.rate = rate
        self.queue = queue.Queue()
        self.available = True
        try:
            import pyttsx3  # noqa: F401
        except Exception as e:      # missing package or no speech driver
            print(f"WARNING: pyttsx3 not available ({e}); speech is disabled.")
            self.available = False
            return
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text):
        if self.available:
            self.queue.put(text)

    def _worker(self):
        import pyttsx3
        while True:
            text = self.queue.get()
            try:
                # A fresh engine per phrase avoids pyttsx3's known
                # "runAndWait() hangs on the second call" problem.
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"TTS error: {e}")


if __name__ == "__main__":
    import time
    s = Speaker()
    s.say("Hello from VocaSight")
    s.say("Call for help")
    time.sleep(5)
