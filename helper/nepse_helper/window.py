"""The plain window, for a computer without Chrome or Edge. The usual one is app_window.py.
It decides nothing: see helper.py."""

import queue
import signal
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from . import Stop, gate, password_store, tms_window
from .helper import CONNECT, FOLDER, LEFT_BEFORE, TMS_ADVICE, Helper
from .system import here


class LoginBox(tk.Toplevel):
    """Asks for a login. self.answer is the list of what was typed, or None."""

    def __init__(self, parent, title, text, fields, keep_text=None, advice=""):
        super().__init__(parent)
        self.title(title)
        self.answer, self.keep = None, tk.BooleanVar(self, False)
        tk.Label(self, text=text, justify="left", wraplength="440p").pack(padx=20, pady=(16, 8), anchor="w")
        self.boxes = []
        for name in fields:
            tk.Label(self, text=name).pack(padx=20, anchor="w")
            hidden = name.startswith("Password")
            box = tk.Entry(self, width=44, show="*" if hidden else "")
            box.pack(padx=20, pady=(0, 8), anchor="w")
            self.boxes.append(box)
        if keep_text:
            tk.Checkbutton(self, text=keep_text, variable=self.keep).pack(padx=16, anchor="w")
            tk.Label(self, text=advice, justify="left", wraplength="440p").pack(padx=20, anchor="w")
        tk.Button(self, text="Continue", command=self._done).pack(pady=14)
        self.bind("<Return>", lambda event: self._done())
        self.boxes[0].focus_set()
        self.transient(parent)
        self.grab_set()

    def _done(self):
        typed = [box.get().strip() if box.cget("show") == "" else box.get() for box in self.boxes]
        if all(typed):
            self.answer = typed
            self.destroy()


class MainWindow:
    def __init__(self, root):
        self.root, self.helper, self.shown, self.answers = root, Helper(), None, queue.Queue()
        self.tms_is_open = self.closing = False
        root.title("NEPSE Quant helper")
        self.sending = tk.BooleanVar(root, False)
        self.mode = tk.Label(root, font=("", 15, "bold"))
        self.mode.pack(padx=20, pady=(16, 6), anchor="w")
        row = tk.Frame(root)
        row.pack(padx=16, anchor="w")
        self.buttons = [tk.Button(row, text=text, command=command) for text, command in (
            ("Connect MeroShare", self.meroshare), ("Connect TMS", self.tms), ("Use downloaded files", self.files),
            ("What will be sent", self.show), ("Forget everything", self.forget))]
        for button in self.buttons:
            button.pack(side="left", padx=4)
        self.send_button = tk.Button(row, text="Send", command=self.send)
        self.status = tk.Label(root, text=LEFT_BEFORE if self.helper.left_before else "Start with Connect MeroShare.", justify="left", wraplength="900p")
        self.status.pack(padx=20, pady=8, anchor="w")
        self.switch = tk.Checkbutton(root, text="Switch on sending to NEPSE Quant", variable=self.sending,
                                     command=self.switch_sending)
        self.switch.pack(side="bottom", padx=16, pady=10, anchor="w")
        frame = tk.Frame(root)
        frame.pack(padx=20, fill="both", expand=True)
        self.text = tk.Text(frame, width=110, height=30, state="disabled")
        self.bar = tk.Scrollbar(frame, command=self.text.yview)
        self.text.config(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if root.tk.call("tk", "windowingsystem") == "aqua":
            root.createcommand("::tk::mac::Quit", self.close)
        self._mode()
        root.update_idletasks()  # not larger than the screen, also when the system enlarges everything
        root.geometry("%dx%d" % (min(root.winfo_reqwidth(), root.winfo_screenwidth() - 40),
                                 min(root.winfo_reqheight(), root.winfo_screenheight() - 120)))

    def close(self):
        """Close the helper. An open TMS window is logged out, closed and deleted first."""
        if self.tms_is_open:
            self.closing = True
            tms_window.close_now.set()
            self.say("Closing the TMS window first.")
        else:
            self.root.destroy()

    # ---- small helpers ----

    def say(self, text):
        self.status.config(text=text)

    def _stopped(self, text):
        self.sending.set(gate.sending_is_on)  # off when the website ended the connection
        self._mode()
        self.say(text)

    def _mode(self):
        on = gate.sending_is_on
        self.mode.config(text="Sending is switched on" if on else "Test on this computer: nothing can be sent")
        if on:
            self.send_button.pack(side="left", padx=4)
        else:
            self.send_button.pack_forget()

    def _put(self, text):
        self.shown = text
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.config(state="disabled")

    def _work(self, job, done):
        """Run job beside the window, so that the window does not freeze."""
        for button in (*self.buttons, self.send_button, self.switch):
            button.config(state="disabled")

        def run():
            try:
                self.answers.put((done, job()))
            except Stop as stop:
                self.answers.put((self._stopped, str(stop).split("\n")[0]))  # the rest is in the file it names
            except Exception as error:  # only the kind is shown: its text could hold something private
                self.answers.put((self.say, "The helper stopped: an error it does not know (%s)." % type(error).__name__))

        threading.Thread(target=run, daemon=True).start()
        self._wait()

    def _wait(self):
        try:
            done, value = self.answers.get_nowait()
        except queue.Empty:
            self.root.after(100, self._wait)
            return
        if done == "still working":
            if not self.closing:
                self.say(value)
            self._wait()
            return
        self.tms_is_open = False
        if self.closing:
            self.root.destroy()
            return
        for button in (*self.buttons, self.send_button, self.switch):
            button.config(state="normal")
        done(value)

    def _login(self, name, title, text, fields, advice=""):
        """The saved login, or what the person types now. (login, keep) or None."""
        try:
            saved = password_store.load(name)
        except Stop as stop:
            self.say(str(stop))
            saved = None
        if saved and messagebox.askyesno(title, "Use the login you saved? Press No to type another one."):
            return saved, True
        box = LoginBox(self.root, title, text, fields, "Keep this login in this computer's password store", advice)
        self.root.wait_window(box)
        keep, box.keep = box.keep.get(), None
        return (box.answer, keep) if box.answer else None

    # ---- the buttons ----

    def meroshare(self):
        login = self._login(password_store.MEROSHARE, "Connect MeroShare",
                            "Your MeroShare login. It goes to MeroShare only.",
                            ("DP number, for example 13700", "Username", "Password"))
        if login:
            self.say("Reading MeroShare.")
            self._work(lambda: self.helper.read_meroshare(*login[0], login[1]), lambda _: self._read("MeroShare was read."))

    def tms(self):
        login = self._login(password_store.TMS, "Connect TMS",
                            "Your TMS login. A TMS window opens and these are filled in there. "
                            "You type the captcha and press Login yourself.",
                            ("Broker number, for example 19", "Client code or user name", "Password"), TMS_ADVICE)
        if login:
            self.say("Opening the TMS window.")
            self.tms_is_open = True
            self._work(lambda: self.helper.read_tms(*login[0], login[1], lambda t: self.answers.put(("still working", t))),
                       lambda out: self._read("TMS was read and logged out." if out else
                                              "TMS was read, but it did not confirm the logout. Its window and cookies were deleted."))

    def files(self):
        folder = filedialog.askdirectory(parent=self.root, initialdir=self.helper.last_folder(),
                                         title="The folder with the files you downloaded")
        if folder:
            self._work(lambda: self.helper.read_files(folder), lambda used: self._read(
                "Used these files: " + ", ".join(used) if used else "No TMS or MeroShare file was found in that folder."))

    def _read(self, text):
        self.show()
        self.say(text + " " + self.status.cget("text"))

    def show(self):
        try:
            shown = self.helper.show()
            self._put(shown)
            if gate.sending_is_on:
                self.say("Nothing has been sent. Read it, then press Send if you agree.")
            else:
                self.say("Nothing was sent. The result is saved in: %s" % self.helper.save_test_result(shown))
        except Stop as stop:
            self.say(str(stop))

    def switch_sending(self):
        if self.sending.get() and not self._account():
            self.sending.set(False)
            self._connect()
            return
        self.helper.switch_sending(self.sending.get())
        self._mode()
        self.show()

    def _account(self):
        try:
            return self.helper.account()
        except Stop as stop:
            self.say(str(stop))
            return None

    def _connect(self):
        """The code from the website and the person's own address, then their yes. Sending stays off until then."""
        box = LoginBox(self.root, "Connect to NEPSE Quant", CONNECT, ("Code from the website", "Your own email address on NEPSE Quant"))
        self.root.wait_window(box)
        if not box.answer:
            self.say("Not connected, so sending stays off.")
            return

        def ask(answer):
            account, ticket = answer
            if messagebox.askyesno("Connect to NEPSE Quant", "The code belongs to the account %s. Is this your own account? "
                                   "What you send will go there." % account):
                self._work(lambda: self.helper.pair_yes(ticket), connected)
            else:
                self.helper.note("You said the account is not yours. Nothing was kept.")
                self.say("Not connected, so sending stays off.")

        def connected(_):
            self.sending.set(True)
            self.switch_sending()

        self.say("Asking NEPSE Quant about the code.")
        self._work(lambda: self.helper.pair(*box.answer), ask)

    def send(self):
        if self.shown is None or self.shown != self.helper.show():
            self.show()
            return
        shown, account = self.shown, self._account()
        if account and messagebox.askyesno("Send", "Send exactly what the window shows to the NEPSE Quant account %s?" % account):
            self._work(lambda: self.helper.send(shown), lambda _: self.say(
                "NEPSE Quant received it. If something in it does not fit what is saved there, it asks you on the website before it saves."))
        elif account:
            self.helper.note("You said no. Nothing was sent.")
            self.say("Nothing was sent.")

    def forget(self):
        if not messagebox.askyesno("Forget everything", "Delete the saved logins, the NEPSE Quant key, and the folder "
                                   "%s with all records and test results?" % FOLDER):
            return
        left = self.helper.forget_everything()
        if left:
            messagebox.showwarning("Forget everything", "Not deleted: " + "; ".join(left))
        else:
            messagebox.showinfo("Forget everything", "Everything the helper stored is deleted. The helper closes now.")
        self.root.destroy()


def run():
    here.prepare_window()
    root = tk.Tk()
    if tk.TkVersion < 8.6:
        raise Stop("The window support of this Python is too old. The one from python.org is new enough.")
    main = MainWindow(root)
    root.report_callback_exception = lambda kind, *_: main.say("An error the helper does not know (%s)." % kind.__name__)
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # for example when its text window is closed
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: main.close())

    def awake():  # gives Python a chance to notice such a signal
        root.after(300, awake)

    awake()
    root.mainloop()
