"""The buttons. This opens a real (hidden) window, so it runs only when asked:
NEPSE_HELPER_WINDOW_TEST=1 python3 -m unittest tests.test_window"""

import os
import time
import unittest

from nepse_helper import gate, helper
from tests import STORE
from tests import pretend_sites as sites


@unittest.skipUnless(os.environ.get("NEPSE_HELPER_WINDOW_TEST"), "opens a window")
class Buttons(unittest.TestCase):
    def test_from_first_start_to_forgetting(self):
        import tkinter as tk

        from nepse_helper import Stop, tms_window, window
        site = sites.Site()
        self.addCleanup(site.server_close)
        self.addCleanup(site.shutdown)
        self.addCleanup(setattr, gate, "_connect", gate._connect)
        gate._connect = sites.connect_to(site)
        STORE.kept.clear()
        root = tk.Tk()
        root.withdraw()
        main = window.MainWindow(root)
        window.messagebox.askyesno = lambda title, text: self.asked.append(text) or True
        window.messagebox.showinfo = lambda *a: None
        self.asked = []

        def wait(text):
            until = time.time() + 10
            while text not in main.status.cget("text"):
                self.assertLess(time.time(), until, main.status.cget("text"))
                root.update()
                time.sleep(0.02)

        def fill(*values, tick=False):
            def act():
                box = next(w for w in root.winfo_children() if isinstance(w, window.LoginBox))
                self.box_texts = [w.cget("text") for w in box.winfo_children() if "text" in w.keys()]
                for entry, value in zip(box.boxes, values):
                    entry.insert(0, value)
                box.keep.set(tick)
                box._done()
            root.after(50, act)

        self.assertIn("nothing can be sent", main.mode.cget("text"))
        self.assertEqual(main.send_button.winfo_manager(), "")
        fill(sites.DP, sites.USER, sites.PASSWORD)
        main.meroshare()
        wait("The result is saved in")
        self.assertEqual(STORE.kept, {})
        self.assertFalse([s for s in site.seen if s[1].startswith("/api/cli")])

        # the account is not theirs: nothing is kept and sending stays off
        window.messagebox.askyesno = lambda title, text: self.asked.append(text) and False
        fill(sites.CODE, sites.EMAIL)
        main.sending.set(True)
        main.switch_sending()
        self.assertIn("somebody sent you a code", self.box_texts[0])
        wait("Not connected")
        self.assertIn("t***@example.com. Is this your own", self.asked.pop())
        self.assertEqual((STORE.kept, main.sending.get(), gate.sending_is_on), ({}, False, False))

        window.messagebox.askyesno = lambda title, text: self.asked.append(text) or True
        fill(sites.CODE, sites.EMAIL)
        main.sending.set(True)
        main.switch_sending()
        wait("then press Send")
        self.asked.clear()
        self.assertEqual(main.send_button.winfo_manager(), "pack")
        self.assertIn("WILL BE SENT", main.shown)
        main.send()
        wait("received it")
        self.assertIn("t***@example.com", self.asked[0])
        self.assertEqual(len(site.posts(helper.PREVIEW)), 1)

        self.assertEqual(main.bar.winfo_manager(), "pack")
        self.assertNotEqual(main.text.cget("yscrollcommand"), "")
        root.after(50, lambda: next(w for w in root.winfo_children() if isinstance(w, window.LoginBox)).destroy())
        main.tms()  # the box says what TMS advises, and closing it does nothing
        destroy, root.destroy = root.destroy, lambda: None
        main.forget()
        root.destroy = destroy
        self.assertEqual(STORE.kept, {})
        self.assertFalse(helper.FOLDER.exists())

        # closing the helper waits until the TMS window is logged out and closed
        ended = []

        def reading(*_):
            tms_window.close_now.wait(5)
            time.sleep(0.3)  # logging out
            ended.append(True)
            raise Stop("closed")

        tms_window.close_now.clear()
        main.helper.read_tms = reading
        main._login = lambda *a: (["19", "a", "b"], False)
        main.tms()
        main.close()
        self.assertEqual(ended, [])
        try:
            until = time.time() + 5
            while time.time() < until:
                root.update()
                time.sleep(0.02)
        except tk.TclError:
            pass  # the window is gone
        self.assertEqual(ended, [True])
        with self.assertRaises(tk.TclError):
            root.winfo_exists()
