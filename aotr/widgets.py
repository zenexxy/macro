"""The parts the window (gui.py) is made of: rounded buttons, switches, lists, tiles. tkinter has none that look like this.

A canvas of tkinter draws without smooth edges. So every shape is a small picture that is calculated here: for each pixel how
far it is from the edge, and from that how much colour it gets. That is sharp at every Windows scaling and needs no package
that the macro doesn't have already.
"""
import sys
import tkinter as tk
from tkinter import font as tkfont

import cv2
import numpy as np

BG, SIDE, CARD, BOX, LINE, RULE = "#18211d", "#111815", "#1f2b26", "#26332d", "#34453d", "#2a3831"
TEXT, MUTED, DIM = "#e9efe9", "#9db0a5", "#66776e"
ACCENT, ON_ACCENT, ON, OFF = "#93d3a9", "#10201a", "#3f9a63", "#46574f"
GO, GO_OVER, STOP, STOP_OVER = "#237a45", "#2a8f52", "#b3261e", "#c9372e"
GREEN, ORANGE, RED = "#35b56a", "#f0a030", "#ff7b70"

# drawn on a field of 20 x 20
ICONS = {"Home": [[(3, 9), (10, 3), (17, 9), (17, 17), (12, 17), (12, 12), (8, 12), (8, 17), (3, 17), (3, 9)]],
         "Fight": [[(4, 16), (16, 4)], [(11, 4), (16, 4), (16, 9)], [(4, 11), (9, 16)]],
         "Mission": [[(5, 18), (5, 4), (16, 4), (13, 7.5), (16, 11), (5, 11)]],
         "Discord": [[(3, 4), (17, 4), (17, 14), (9, 14), (5, 17), (5, 14), (3, 14), (3, 4)]],
         "Settings": [[(3, 6), (11, 6)], [(15, 6), (17, 6)], [(3, 14), (5, 14)], [(9, 14), (17, 14)]]}
RINGS = {"Settings": [(13, 6, 2), (7, 14, 2)]}


# -- pictures ----------------------------------------------------------------------
def _rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float)


class Drawing:
    """A picture on one colour. Everything painted on it has smooth edges."""

    def __init__(self, w, h, back):
        self.w, self.h = max(1, int(w)), max(1, int(h))
        self.y, self.x = np.mgrid[0:self.h, 0:self.w] + .5
        self.rgb = np.tile(_rgb(back), (self.h, self.w, 1))

    def _paint(self, distance, colour):
        """distance = of every pixel from the edge of the shape, below 0 inside."""
        self.rgb += np.clip(.5 - distance, 0, 1)[..., None] * (_rgb(colour) - self.rgb)

    def box(self, x0, y0, x1, y1, r, colour):
        dx = np.abs(self.x - (x0 + x1) / 2) - (x1 - x0) / 2 + r
        dy = np.abs(self.y - (y0 + y1) / 2) - (y1 - y0) / 2 + r
        self._paint(np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r, colour)
        return self

    def framed(self, r, fill, line, wide=1):
        self.box(0, 0, self.w, self.h, r, line)
        return self.box(wide, wide, self.w - wide, self.h - wide, max(0, r - wide), fill)

    def dot(self, x, y, r, colour):
        self._paint(np.hypot(self.x - x, self.y - y) - r, colour)
        return self

    def ring(self, x, y, r, wide, colour):
        self._paint(np.abs(np.hypot(self.x - x, self.y - y) - r) - wide / 2, colour)
        return self

    def line(self, points, wide, colour):
        far = np.full((self.h, self.w), 1e9)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            long = (bx - ax) ** 2 + (by - ay) ** 2
            t = np.clip(((self.x - ax) * (bx - ax) + (self.y - ay) * (by - ay)) / max(long, 1e-9), 0, 1)
            far = np.minimum(far, np.hypot(self.x - ax - t * (bx - ax), self.y - ay - t * (by - ay)))
        self._paint(far - wide / 2, colour)
        return self

    def photo(self, master, rows=None):
        part = self.rgb[slice(*rows)] if rows else self.rgb
        data = cv2.imencode(".png", np.round(part[..., ::-1]).astype(np.uint8))[1].tobytes()
        return tk.PhotoImage(master=master, data=data)


class Look:
    """Sizes and fonts for the scaling of this screen, and what the parts share."""

    def __init__(self, root):
        self.root = root
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        self.fonts, self.photos = {}, {}
        self.by_key = False     # the last thing was a key: only then the part in use gets a frame
        self.page = None        # the page the mouse wheel moves
        root.bind("<KeyPress>", lambda _e: setattr(self, "by_key", True), add="+")
        root.bind("<ButtonPress>", self._clicked, add="+")
        root.bind("<MouseWheel>", self._wheel, add="+")

    def px(self, n):
        return round(n * self.scale)

    def font(self, size, bold=False):
        key = size, bold
        if key not in self.fonts:
            family = "Segoe UI Semibold" if bold and sys.platform == "win32" else "Segoe UI"
            self.fonts[key] = tkfont.Font(self.root, family=family, size=-self.px(size))
        return self.fonts[key]

    def photo(self, key, make):
        """The picture that make() draws. The same one is only drawn once."""
        if key not in self.photos:
            self.photos[key] = make().photo(self.root)
        return self.photos[key]

    def _clicked(self, event):
        self.by_key = False
        if isinstance(event.widget, (tk.Frame, tk.Label, tk.Tk)):
            self.root.focus_set()       # a click next to a text field ends the typing

    def _wheel(self, event):
        if self.page is not None and event.delta:
            self.page.move(-event.delta / 120)


def dark_title(root):
    """The bar of Windows above the window in the colours of the window. Older Windows just leaves it as it is."""
    try:
        import ctypes
        hwnd = int(root.wm_frame(), 16)
        for what, value in ((20, 1), (35, _colorref(SIDE)), (36, _colorref(MUTED))):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, what, ctypes.byref(ctypes.c_int(value)), 4)
    except Exception:
        pass


def _colorref(colour):
    r, g, b = (int(v) for v in _rgb(colour))
    return r | g << 8 | b << 16


# -- parts that can be clicked -------------------------------------------------------
class Part(tk.Canvas):
    """Something to click, also with Tab and the space bar. draw() puts it on the canvas again."""

    def __init__(self, parent, look, w, h, command=None):
        super().__init__(parent, width=w, height=h, bg=parent.cget("bg"), highlightthickness=0, bd=0, takefocus=1, cursor="hand2")
        self.look, self.wide, self.high, self.command = look, w, h, command
        self.over = self.held = self.used = self.off = False
        self.bind("<Enter>", lambda _e: self._now(over=True))
        self.bind("<Leave>", lambda _e: self._now(over=False))
        self.bind("<ButtonPress-1>", self._down)
        self.bind("<ButtonRelease-1>", self._up)
        self.bind("<FocusIn>", lambda _e: self._now(used=True))
        self.bind("<FocusOut>", lambda _e: self._now(used=False))
        for key in ("<space>", "<Return>"):
            self.bind(key, lambda _e: self.invoke())

    def _now(self, **what):
        for name, value in what.items():
            setattr(self, name, value)
        self.draw()

    def _down(self, _event):
        self.held = not self.off
        if self.held:
            self.focus_set()

    def _up(self, event):
        held, self.held = self.held, False
        if held and 0 <= event.x < self.wide and 0 <= event.y < self.high:
            self.invoke()

    def invoke(self):
        if not self.off:
            self.press()

    def press(self):
        if self.command:
            self.command()

    def switch_off(self, off):
        self.off = bool(off)
        self.configure(cursor="" if self.off else "hand2", takefocus=0 if self.off else 1)
        self.draw()

    @property
    def framed(self):
        return self.used and self.look.by_key

    def _box(self, r, fill, line):
        """The rounded box behind the part."""
        back, frame, px = self.cget("bg"), self.framed, self.look.px
        key = "box", self.wide, self.high, back, r, fill, line, frame
        photo = self.look.photo(key, lambda: Drawing(self.wide, self.high, back).framed(
            px(r), fill, ACCENT if frame else line, px(2) if frame else max(1, px(1))))
        self.create_image(0, 0, anchor="nw", image=photo)

    def draw(self):
        raise NotImplementedError


class Button(Part):
    """kind: plain, go (green) or stop (red)."""

    def __init__(self, parent, look, text, command=None, kind="plain", wide=None, high=36, size=14):
        self.text, self.kind, self.fixed, self.size = text, kind, wide, size
        super().__init__(parent, look, 1, look.px(high), command)
        self.set(text)

    def set(self, text=None, kind=None, off=None):
        self.text, self.kind = self.text if text is None else text, kind or self.kind
        self.wide = self.fixed or self.look.font(self.size, True).measure(self.text) + self.look.px(30)
        self.configure(width=self.wide)
        self.switch_off(self.off if off is None else off)

    def draw(self):
        self.delete("all")
        fill, line, text = {"plain": (LINE if self.over else BOX, LINE, TEXT), "go": (GO_OVER if self.over else GO,) * 2 + ("#ffffff",),
                            "stop": (STOP_OVER if self.over else STOP,) * 2 + ("#ffffff",)}[self.kind]
        if self.off:
            fill, line, text = CARD, RULE, DIM
        self._box(8 if self.kind == "plain" else 10, fill, line)
        self.create_text(self.wide // 2, self.high // 2, text=self.text, fill=text, font=self.look.font(self.size, True))


class Nav(Part):
    """A page in the list on the left."""

    def __init__(self, parent, look, text, wide, command):
        self.text, self.current, self.news = text, False, False
        super().__init__(parent, look, wide, look.px(42), command)
        self.draw()

    def set(self, current=None, news=None):
        self.current = self.current if current is None else current
        self.news = self.news if news is None else news
        self.draw()

    def draw(self):
        self.delete("all")
        px, bright = self.look.px, TEXT if self.current or self.over else MUTED
        back = BOX if self.current else self.cget("bg")
        self._box(8, back, back)

        def icon():
            side, by = px(20), px(20) / 20
            d = Drawing(side, side, back)
            for points in ICONS[self.text]:
                d.line([(x * by, y * by) for x, y in points], 1.6 * by, bright)
            for x, y, r in RINGS.get(self.text, ()):
                d.ring(x * by, y * by, r * by, 1.6 * by, bright)
            return d
        self.create_image(px(12), self.high // 2, anchor="w", image=self.look.photo(("icon", self.text, back, bright), icon))
        self.create_text(px(43), self.high // 2, anchor="w", text=self.text, fill=bright, font=self.look.font(15, True))
        if self.news:
            photo = self.look.photo(("news", back), lambda: Drawing(px(10), px(10), back).dot(px(10) / 2, px(10) / 2, px(4), ORANGE))
            self.create_image(self.wide - px(14), self.high // 2, anchor="e", image=photo)


class Switch(Part):
    def __init__(self, parent, look, var, command=None):
        self.var = var
        super().__init__(parent, look, look.px(42), look.px(24), command)
        var.trace_add("write", lambda *_: self.draw())
        self.draw()

    def press(self):
        self.var.set(not self.var.get())
        super().press()

    def draw(self):
        self.delete("all")
        on, px, back, frame = bool(self.var.get()), self.look.px, self.cget("bg"), self.framed
        track, knob = (RULE, DIM) if self.off else (ON if on else OFF, "#ffffff")

        def picture():
            d = Drawing(self.wide, self.high, back).box(0, 0, self.wide, self.high, self.high / 2, ACCENT if frame else track)
            if frame:
                d.box(px(2), px(2), self.wide - px(2), self.high - px(2), self.high / 2 - px(2), track)
            return d.dot(self.wide - self.high / 2 if on else self.high / 2, self.high / 2, self.high / 2 - px(3.4), knob)
        self.create_image(0, 0, anchor="nw", image=self.look.photo(("switch", back, on, track, knob, frame), picture))


class Chip(Part):
    """A small button that is on or off. With a value it is one of several: a click chooses that value."""

    def __init__(self, parent, look, text, var, value=None, command=None):
        self.text, self.var, self.value = text, var, value
        super().__init__(parent, look, look.font(14, True).measure(text) + look.px(24), look.px(32), command)
        var.trace_add("write", lambda *_: self.draw())
        self.draw()

    @property
    def on(self):
        return self.var.get() == self.value if self.value is not None else bool(self.var.get())

    def press(self):
        self.var.set(self.value if self.value is not None else not self.var.get())
        super().press()

    def draw(self):
        self.delete("all")
        on = self.on
        self._box(7, ACCENT if on else LINE if self.over else BOX, TEXT if on and self.framed else ACCENT if on else LINE)
        self.create_text(self.wide // 2, self.high // 2, text=self.text, fill=ON_ACCENT if on else TEXT, font=self.look.font(14, on))


class Pick(Part):
    """One of several, in a list that opens below it."""

    def __init__(self, parent, look, var, values, command=None):
        self.var, self.values = var, list(values)
        super().__init__(parent, look, 1, look.px(38), command)
        var.trace_add("write", lambda *_: self.draw())
        self.bind("<Down>", lambda _e: self.invoke())
        self.set()

    def set(self, values=None, off=None):
        self.values = self.values if values is None else list(values)
        self.wide = max([self.look.font(15).measure(v) for v in self.values] + [self.look.px(90)]) + self.look.px(46)
        self.configure(width=self.wide)
        self.switch_off(self.off if off is None else off)

    def press(self):
        Popup(self, [(v, v) for v in self.values], self.var.get(), self._chosen)

    def _chosen(self, value):
        self.var.set(value)
        super().press()

    def draw(self):
        self.delete("all")
        px, text = self.look.px, DIM if self.off else TEXT
        fill = CARD if self.off else LINE if self.over else BOX
        self._box(8, fill, RULE if self.off else LINE)
        self.create_text(px(12), self.high // 2, anchor="w", text=self.var.get(), fill=text, font=self.look.font(15))
        arrow = self.look.photo(("arrow", fill, self.off), lambda: Drawing(px(12), px(8), fill).line(
            [(px(2), px(2)), (px(6), px(6)), (px(10), px(2))], px(1.6), DIM if self.off else MUTED))
        self.create_image(self.wide - px(12), self.high // 2, anchor="e", image=arrow)


class Popup(tk.Toplevel):
    """The list of a Pick or a Tile: [(value, its name)]. A click next to it, Escape or another window closes it."""

    def __init__(self, owner, entries, now, done):
        look, px = owner.look, owner.look.px
        super().__init__(owner, bg=LINE)
        self.withdraw()
        self.overrideredirect(True)
        self.owner, self.done, self.values = owner, done, [value for value, _ in entries]
        self.at = self.values.index(now) if now in self.values else -1
        inside = tk.Frame(self, bg=BOX, padx=px(4), pady=px(4))
        inside.pack(padx=max(1, px(1)), pady=max(1, px(1)), fill="both", expand=True)
        self.rows = []
        for i, (value, name) in enumerate(entries):
            row = tk.Label(inside, text=name, bg=BOX, fg=ACCENT if value == now else TEXT, anchor="w", padx=px(10), pady=px(5),
                           font=look.font(15, value == now), cursor="hand2")
            row.pack(fill="x")
            row.bind("<Enter>", lambda _e, i=i: self._mark(i))
            row.bind("<ButtonRelease-1>", lambda _e, i=i: self._take(i))
            self.rows.append(row)
        self.update_idletasks()
        w, h = max(owner.wide, self.winfo_reqwidth()), self.winfo_reqheight()
        x, y = owner.winfo_rootx(), owner.winfo_rooty() + owner.high + px(3)
        if y + h > self.winfo_vrooty() + self.winfo_vrootheight() - px(48):
            y = owner.winfo_rooty() - h - px(3)     # no room below
        self.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.bind("<ButtonPress>", self._pressed)
        self.bind("<FocusOut>", self._left)
        self.bind("<Escape>", lambda _e: self.close())
        self.bind("<Up>", lambda _e: self._mark((self.at - 1) % len(self.rows)))
        self.bind("<Down>", lambda _e: self._mark((self.at + 1) % len(self.rows)))
        for key in ("<Return>", "<space>"):
            self.bind(key, lambda _e: self._take(self.at))
        self._mark(self.at)
        self.deiconify()
        self.lift()
        self.focus_force()
        try:
            self.grab_set()     # clicks into the window come here first
        except tk.TclError:
            pass

    def _mark(self, i):
        self.at = i
        for n, row in enumerate(self.rows):
            row.configure(bg=LINE if n == i else BOX)

    def _pressed(self, event):
        x, y = event.x_root - self.winfo_rootx(), event.y_root - self.winfo_rooty()
        if not (0 <= x < self.winfo_width() and 0 <= y < self.winfo_height()):
            self.close()

    def _left(self, event):
        if event.widget is self:
            self.close(back=False)

    def _take(self, i):
        if 0 <= i < len(self.values):
            self.close()
            self.done(self.values[i])

    def close(self, back=True):
        if self.winfo_exists():
            self.grab_release()
            self.destroy()
            if back and self.owner.winfo_exists():
                self.owner.focus_set()


class _Half(Part):
    """The upper or the lower half of a Tile."""

    def __init__(self, tile, look, w, h, lower):
        self.tile, self.lower = tile, lower
        super().__init__(tile, look, w, h)

    def press(self):
        self.tile.open(self)

    def draw(self):
        self.tile.draw()


class Tile(tk.Frame):
    """A place in a combo: the slot, and below it the range when there is one. The first free place is a plus."""

    def __init__(self, parent, look, slot, slots, none, chosen, range_var=None, ranges=(), range_chosen=None):
        super().__init__(parent, bg=parent.cget("bg"))
        self.look, self.slot, self.slots, self.none, self.chosen = look, slot, slots, none, chosen
        self.range_var, self.ranges, self.range_chosen = range_var, ranges, range_chosen
        self.first = True       # the first free place: it shows the plus. The ones behind it show nothing
        self.halves = []
        for lower in (False, True)[:1 if range_var is None else 2]:
            self.halves.append(_Half(self, look, look.px(74), look.px(28 if lower else 46), lower))
            self.halves[-1].pack()
        slot.trace_add("write", lambda *_: self.draw())
        if range_var is not None:
            range_var.trace_add("write", lambda *_: self.draw())
        self.draw()

    @property
    def free(self):
        return self.slot.get() == self.none

    def show(self, first):
        """After the combo was changed. first = nothing is in the places before it that is free."""
        self.first = first
        for half in self.halves:
            half.off = self.free and (half.lower or not first)
            half.configure(cursor="" if half.off else "hand2", takefocus=0 if half.off else 1)
        self.draw()

    def open(self, half):
        if half.lower:
            Popup(half, [(r, r) for r in self.ranges], self.range_var.get(), self._new_range)
        else:
            Popup(half, [(s, f"Slot {s}") for s in self.slots] + ([] if self.free else [(self.none, "Remove")]), self.slot.get(), self._new_slot)

    def _new_slot(self, value):
        self.slot.set(value)
        self.chosen()

    def _new_range(self, value):
        self.range_var.set(value)
        self.range_chosen()

    def draw(self):
        if len(self.halves) < 1 + (self.range_var is not None):
            return      # not finished yet
        px, back, free = self.look.px, self.cget("bg"), self.free
        w, h, top = self.halves[0].wide, sum(half.high for half in self.halves), self.halves[0].high
        over, frame = any(half.over and not half.off for half in self.halves), any(half.framed for half in self.halves)
        fill, line = (back, back) if free and not self.first else (CARD if over else back, MUTED if over else LINE) if free \
            else (BOX, MUTED if over else LINE)
        if frame:
            line = ACCENT
        for half in self.halves:
            half.delete("all")
            key = "tile", w, h, back, fill, line, free, half.lower
            if key not in self.look.photos:
                d = Drawing(w, h, back).framed(px(9), fill, line, max(1, px(1)))
                if not free and len(self.halves) == 2:
                    d.box(0, top, w, top + max(1, px(1)), 0, LINE)
                self.look.photos[key] = d.photo(self, (top, h) if half.lower else (0, top))
            half.create_image(0, 0, anchor="nw", image=self.look.photos[key])
            if free and not self.first:
                continue
            if half.lower:
                half.create_text(w // 2, half.high // 2, text="Add" if free else self.range_var.get(),
                                 fill=TEXT if half.over and not half.off else MUTED, font=self.look.font(13))
            else:
                half.create_text(w // 2, half.high // 2, text="+" if free else self.slot.get(), fill=MUTED if free else TEXT,
                                 font=self.look.font(23, not free))


# -- numbers and text ------------------------------------------------------------------
class Stepper(tk.Canvas):
    """A number with - and +. A click on the number lets you type it. show = how it is written, for example "4 min"."""

    def __init__(self, parent, look, var, low, high, step, show, command=None):
        self.look, self.var, self.low, self.top, self.step, self.show, self.command = look, var, low, high, step, show, command
        px = look.px
        self.wide, self.high, self.side = px(136), px(38), px(36)
        super().__init__(parent, width=self.wide, height=self.high, bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.typing, self.over, self.before, self.again = False, 0, None, None
        self.entry = tk.Entry(self, bg=BOX, fg=TEXT, insertbackground=TEXT, selectbackground=ON, selectforeground="#ffffff", relief="flat",
                              bd=0, highlightthickness=0, justify="center", font=look.font(15, True))
        self.entry.bind("<FocusIn>", self._start)
        self.entry.bind("<FocusOut>", lambda _e: self._end())
        self.entry.bind("<Return>", lambda _e: self.look.root.focus_set())
        self.entry.bind("<Escape>", lambda _e: self._end(keep=False))
        self.entry.bind("<Up>", lambda _e: self._key(1))
        self.entry.bind("<Down>", lambda _e: self._key(-1))
        self.bind("<Motion>", lambda e: self._over(self._which(e.x)))
        self.bind("<Leave>", lambda _e: self._over(0))
        self.bind("<ButtonPress-1>", self._down)
        self.bind("<ButtonRelease-1>", self._up)
        var.trace_add("write", lambda *_: self._write())
        self.draw()
        self._write()

    def _which(self, x):
        return -1 if x < self.side else 1 if x >= self.wide - self.side else 0

    def _over(self, which):
        if which != self.over:
            self.over = which
            self.configure(cursor="hand2" if which else "")
            self.draw()

    def draw(self):
        self.delete("all")
        px, w, h = self.look.px, self.wide, self.high
        line, over = ACCENT if self.typing else LINE, self.over

        def picture():
            d, m, a = Drawing(w, h, self.cget("bg")).framed(px(8), BOX, line, max(1, px(1))), h / 2, px(5)
            for sign, x in ((-1, self.side / 2), (1, w - self.side / 2)):
                if sign == over:
                    d.box(x - px(15), px(4), x + px(15), h - px(4), px(6), LINE)
                d.line([(x - a, m), (x + a, m)], px(1.7), TEXT)
                if sign > 0:
                    d.line([(x, m - a), (x, m + a)], px(1.7), TEXT)
            return d
        self.create_image(0, 0, anchor="nw", image=self.look.photo(("stepper", self.cget("bg"), line, over), picture))
        self.create_window(w // 2, h // 2, window=self.entry, width=w - 2 * self.side, height=h - px(10))

    def _write(self, text=None):
        if text is None and self.typing:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, self.show(self.var.get()) if text is None else text)

    def _start(self, _event):
        self.typing = True
        self._write("%g" % self.var.get())
        self.entry.select_range(0, "end")
        self.draw()

    def _end(self, keep=True):
        if not self.typing:
            return
        if keep:
            self.commit()
        self.typing = False
        self._write()
        self.draw()
        if not keep:
            self.look.root.focus_set()

    def commit(self, tell=True):
        """What was typed becomes the number. Nonsense = it stays as it was."""
        if not self.typing:
            return
        try:
            value = float(self.entry.get().strip().replace(",", "."))
        except ValueError:
            return
        if value == value:      # not "nan"
            self._put(value, tell)

    def _put(self, value, tell):
        value = max(self.low, min(self.top, value))
        value = int(value) if isinstance(self.var, tk.IntVar) else round(value, 2)
        if value != self.var.get():
            self.var.set(value)
            if tell and self.command:
                self.command()

    def _one(self, sign, tell):
        """To the next full step: with steps of 5 from 87 to 90."""
        self.commit(tell=False)
        now = self.var.get() / self.step
        self._put((np.floor(now + 1e-6) + 1 if sign > 0 else np.ceil(now - 1e-6) - 1) * self.step, tell)

    def _key(self, sign):
        self._one(sign, True)
        self._write("%g" % self.var.get())
        return "break"

    def _down(self, event):
        sign = self._which(event.x)
        if sign:
            self.look.root.focus_set()
            self._end()
            self.before = self.var.get()
            self._one(sign, False)
            self.again = self.after(450, lambda: self._go_on(sign))

    def _go_on(self, sign):
        self._one(sign, False)
        self.again = self.after(70, lambda: self._go_on(sign))

    def _up(self, _event):
        if self.again is not None:
            self.after_cancel(self.again)
            self.again = None
            if self.var.get() != self.before and self.command:
                self.command()


class Field(tk.Canvas):
    """A line of text to type, as wide as there is room. show = the character that hides it."""

    def __init__(self, parent, look, var, done, show=""):
        self.look, self.typing = look, False
        super().__init__(parent, height=look.px(40), width=look.px(200), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.entry = tk.Entry(self, textvariable=var, show=show, bg=BOX, fg=TEXT, insertbackground=TEXT, selectbackground=ON,
                              selectforeground="#ffffff", relief="flat", bd=0, highlightthickness=0, font=look.font(15))
        self.entry.bind("<FocusIn>", lambda _e: self._now(True))
        self.entry.bind("<FocusOut>", lambda _e: (self._now(False), done()))
        self.entry.bind("<Return>", lambda _e: look.root.focus_set())
        self.entry.bind("<<Paste>>", lambda _e: self.after(50, done), add="+")
        self.bind("<Configure>", lambda _e: self.draw())

    def _now(self, typing):
        self.typing = typing
        self.draw()

    def draw(self):
        px, w, h = self.look.px, self.winfo_width(), self.look.px(40)
        self.delete("all")
        self.photo = Drawing(w, h, self.cget("bg")).framed(px(8), BOX, ACCENT if self.typing else LINE, max(1, px(1))).photo(self)
        self.create_image(0, 0, anchor="nw", image=self.photo)
        self.create_window(w // 2, h // 2, window=self.entry, width=max(1, w - px(24)), height=h - px(10))


# -- things to look at -----------------------------------------------------------------
class Dot(tk.Canvas):
    def __init__(self, parent, look, size=11):
        self.look, self.size, self.colour = look, look.px(size), None
        super().__init__(parent, width=self.size, height=self.size, bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.set(MUTED)

    def set(self, colour):
        if colour != self.colour:
            self.colour, back, s = colour, self.cget("bg"), self.size
            self.delete("all")
            self.create_image(0, 0, anchor="nw", image=self.look.photo(("dot", back, s, colour), lambda: Drawing(s, s, back).dot(s / 2, s / 2, s / 2, colour)))


class Numbers(tk.Canvas):
    """The numbers of the run on a card, three in a row. A new number doesn't move anything."""

    def __init__(self, parent, look, names):
        self.look, self.names, self.values = look, names, ["0"] * len(names)
        self.rows = -(-len(names) // 3)
        super().__init__(parent, height=look.px(16 + 73 * self.rows), width=look.px(300), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self.draw())

    def show(self, values):
        for i, value in enumerate(values):
            if value != self.values[i]:
                self.values[i] = value
                self.itemconfigure(f"value{i}", text=value)

    def draw(self):
        px, w, h = self.look.px, self.winfo_width(), self.winfo_height()
        self.delete("all")
        self.photo = Drawing(w, h, self.cget("bg")).box(0, 0, w, h, px(12), CARD).photo(self)
        self.create_image(0, 0, anchor="nw", image=self.photo)
        for i, name in enumerate(self.names):
            x, y = px(22) + i % 3 * (w - px(22)) // 3, px(14) + i // 3 * px(73)
            self.create_text(x, y, anchor="nw", text=self.values[i], fill=TEXT, font=self.look.font(22, True), tags=f"value{i}")
            self.create_text(x, y + px(32), anchor="nw", text=name, fill=MUTED, font=self.look.font(13))


class Flow(tk.Frame):
    """Puts its parts next to each other and starts a new row when there is no room."""

    def __init__(self, parent, look, gap=6):
        super().__init__(parent, bg=parent.cget("bg"))
        self.gap, self.parts = look.px(gap), []
        self.bind("<Configure>", lambda e: self.lay(e.width))

    def add(self, part):
        self.parts.append(part)
        return part

    def lay(self, wide):
        x = y = high = 0
        for part in self.parts:
            w, h = part.winfo_reqwidth(), part.winfo_reqheight()
            if x and x + w > wide:
                x, y = 0, y + high + self.gap
            part.place(x=x, y=y)
            x, high = x + w + self.gap, h
        if self.winfo_reqheight() != y + high:
            self.configure(height=y + high)


class Bar(tk.Canvas):
    """A thin scroll bar that is only there when there is something to scroll. view = xview or yview of what it moves."""

    def __init__(self, parent, look, view):
        self.look, self.view, self.part, self.at = look, view, (0.0, 1.0), None
        super().__init__(parent, width=look.px(8), bg=parent.cget("bg"), highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<ButtonPress-1>", self._down)
        self.bind("<B1-Motion>", self._drag)

    def set(self, low, high):
        self.part = float(low), float(high)
        self.draw()

    def draw(self):
        self.delete("all")
        (low, high), w, h = self.part, self.winfo_width(), self.winfo_height()
        if high - low < .999 and h > 20:
            y0, y1 = low * h, max(high * h, low * h + self.look.px(24))
            self.create_line(w / 2, y0 + w / 2, w / 2, y1 - w / 2, width=self.look.px(6), fill=LINE, capstyle="round")

    def _down(self, event):
        low, high = self.part
        at = event.y / max(1, self.winfo_height())
        self.at = at - low if low <= at <= high else (high - low) / 2
        self._drag(event)

    def _drag(self, event):
        self.view("moveto", event.y / max(1, self.winfo_height()) - self.at)


class Page(tk.Frame):
    """A page that scrolls when the window is too low for it. Put things into .inside."""

    def __init__(self, parent, look):
        super().__init__(parent, bg=BG)
        self.look = look
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0, yscrollincrement=1)
        self.bar = Bar(self, look, self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y", padx=(0, look.px(4)), pady=look.px(6))
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inside = tk.Frame(self.canvas, bg=BG, padx=look.px(30), pady=look.px(22))
        self.window = self.canvas.create_window(0, 0, anchor="nw", window=self.inside)
        self.inside.bind("<Configure>", lambda _e: self._fit())
        self.canvas.bind("<Configure>", lambda e: (self.canvas.itemconfigure(self.window, width=min(e.width, look.px(860))), self._fit()))

    def _fit(self):
        self.canvas.configure(scrollregion=(0, 0, 1, max(self.inside.winfo_reqheight(), self.canvas.winfo_height())))

    def move(self, notches):
        self.canvas.yview_scroll(round(notches * self.look.px(60)), "units")
