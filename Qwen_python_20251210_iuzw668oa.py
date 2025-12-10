# main.py
import tkinter as tk
from tkinter import ttk
from predictor import PredictiveModel

class PredictiveKeyboardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Predictive Keyboard")
        self.root.geometry("600x400")

        self.model = PredictiveModel()  # loads Brown corpus

        # Text display
        self.text_box = tk.Text(root, height=8, font=("Arial", 14))
        self.text_box.pack(padx=10, pady=10, fill=tk.BOTH)

        # Suggestions frame
        self.suggestion_frame = tk.Frame(root)
        self.suggestion_frame.pack(pady=5)
        self.suggestion_labels = []
        for i in range(5):
            lbl = tk.Label(
                self.suggestion_frame,
                text="",
                relief="raised",
                padx=10,
                pady=5,
                bg="#e0e0e0",
                font=("Arial", 12)
            )
            lbl.grid(row=0, column=i, padx=3)
            lbl.bind("<Button-1>", lambda e, idx=i: self.select_suggestion(idx))
            self.suggestion_labels.append(lbl)

        # Bind key events
        self.text_box.bind("<KeyRelease>", self.on_key_release)
        self.text_box.bind("<KeyPress>", self.on_key_press)
        self.text_box.focus()

        self.update_suggestions()

    def get_context_and_prefix(self):
        text = self.text_box.get("1.0", tk.END).strip()
        words = text.split()
        if not words:
            return [], ""
        # Check if last word is incomplete (no trailing space)
        cursor_index = self.text_box.index(tk.INSERT)
        line, col = map(int, cursor_index.split("."))
        current_line = self.text_box.get(f"{line}.0", f"{line}.{col}").strip()
        if current_line and ' ' in current_line:
            last_part = current_line.split()[-1]
        else:
            last_part = current_line

        if words and len(words[-1]) == len(last_part):  # full word typed
            context = words[-2:] if len(words) >= 2 else words[:]
            prefix = ""
        else:
            context = words[:-1][-2:] if len(words) > 1 else words[:-1]
            prefix = last_part
        return context, prefix

    def update_suggestions(self):
        context, prefix = self.get_context_and_prefix()
        suggestions = self.model.predict_next(context, prefix, top_k=5)
        # Pad to 5
        suggestions += [""] * (5 - len(suggestions))
        for i, word in enumerate(suggestions):
            self.suggestion_labels[i].config(text=word if word else "—")

    def on_key_release(self, event):
        # Ignore modifier keys
        if event.keysym in ("Shift_L", "Shift_R", "Control_L", "Alt_L", "Caps_Lock"):
            return
        self.update_suggestions()

    def on_key_press(self, event):
        # Handle Enter, Space, Backspace manually if needed
        pass

    def select_suggestion(self, idx):
        context, prefix = self.get_context_and_prefix()
        suggestions = self.model.predict_next(context, prefix, top_k=5)
        if idx < len(suggestions) and suggestions[idx]:
            word = suggestions[idx]
            # Replace the current partial word with full suggestion
            if prefix:
                # Delete prefix chars
                for _ in range(len(prefix)):
                    self.text_box.delete("insert-1c")
            self.text_box.insert(tk.INSERT, word + " ")
            self.update_suggestions()

if __name__ == "__main__":
    root = tk.Tk()
    app = PredictiveKeyboardApp(root)
    root.mainloop()