"""Copy rendered chart images or create PNG files for user-controlled sharing."""
from datetime import datetime
from io import BytesIO
from pathlib import Path
import os
import shutil
import subprocess
import sys
import uuid
from core import write_json


class ClipboardUnavailable(RuntimeError):
    pass


def figure_png(figure):
    stream=BytesIO()
    figure.savefig(stream,format="png",dpi=180,bbox_inches="tight",facecolor="white")
    return stream.getvalue()


def save_share_image(figure,directory,metadata=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    name=datetime.now().strftime("graph_%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:6]
    path=directory/(name+".png")
    path.write_bytes(figure_png(figure))
    write_json(path.with_suffix(".view.json"),metadata or {})
    return path


_gtk_owners={}


def _gtk_copy(png,root):
    try:
        import gi
        gi.require_version("Gtk","3.0")
        from gi.repository import Gtk,Gdk,GdkPixbuf,GLib
        initialized=Gtk.init_check([])
        if not (initialized[0] if isinstance(initialized,tuple) else initialized):
            raise ClipboardUnavailable("デスクトップに接続できません")
        loader=GdkPixbuf.PixbufLoader.new_with_type("png")
        loader.write(png);loader.close()
        clipboard=Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clipboard.set_image(loader.get_pixbuf())
        key=id(root)
        first=key not in _gtk_owners
        _gtk_owners[key]=(clipboard,loader.get_pixbuf())
        if first:
            context=GLib.MainContext.default()
            def pump():
                try:
                    if not root.winfo_exists():
                        _gtk_owners.pop(key,None);return
                    for _ in range(20):
                        if not context.pending():break
                        context.iteration(False)
                    root.after(40,pump)
                except Exception:
                    _gtk_owners.pop(key,None)
            root.after(0,pump)
        return "GTK"
    except (ImportError,ValueError,RuntimeError) as error:
        raise ClipboardUnavailable(str(error)) from error


def _windows_copy(png):
    import ctypes
    from ctypes import wintypes
    from PIL import Image
    image=Image.open(BytesIO(png)).convert("RGB")
    stream=BytesIO();image.save(stream,format="BMP");dib=stream.getvalue()[14:]
    user32,kernel32=ctypes.windll.user32,ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes=[wintypes.UINT,ctypes.c_size_t];kernel32.GlobalAlloc.restype=ctypes.c_void_p
    kernel32.GlobalLock.argtypes=[ctypes.c_void_p];kernel32.GlobalLock.restype=ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes=[ctypes.c_void_p]
    kernel32.GlobalFree.argtypes=[ctypes.c_void_p]
    user32.OpenClipboard.argtypes=[wintypes.HWND]
    user32.SetClipboardData.argtypes=[wintypes.UINT,ctypes.c_void_p];user32.SetClipboardData.restype=ctypes.c_void_p
    if not user32.OpenClipboard(None):raise ClipboardUnavailable("クリップボードを開けません")
    handle=None
    try:
        handle=kernel32.GlobalAlloc(0x0002,len(dib))
        if not handle:raise ClipboardUnavailable("画像用メモリを確保できません")
        pointer=kernel32.GlobalLock(handle)
        if not pointer:raise ClipboardUnavailable("画像用メモリを使用できません")
        ctypes.memmove(pointer,dib,len(dib));kernel32.GlobalUnlock(handle)
        if not user32.EmptyClipboard() or not user32.SetClipboardData(8,handle):
            raise ClipboardUnavailable("画像をクリップボードへ書き込めません")
        handle=None
        return "Windows"
    finally:
        user32.CloseClipboard()
        if handle:kernel32.GlobalFree(handle)


def copy_image(png,root):
    if sys.platform=="win32":return _windows_copy(png)
    if sys.platform.startswith("linux"):
        # GTK integrates with the existing Tk event loop and requires no command-line helper.
        if root is not None:
            try:return _gtk_copy(png,root)
            except ClipboardUnavailable:pass
        wl=shutil.which("wl-copy") if os.environ.get("WAYLAND_DISPLAY") else None
        command=[wl,"--type","image/png"] if wl else None
        if command is None:
            xclip=shutil.which("xclip")
            if xclip:command=[xclip,"-selection","clipboard","-t","image/png","-i"]
        if command:
            try:
                subprocess.run(command,input=png,check=True,timeout=10,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                return "Wayland" if wl else "X11"
            except (OSError,subprocess.SubprocessError) as error:
                raise ClipboardUnavailable(str(error)) from error
    raise ClipboardUnavailable("この環境では画像コピーを使用できません。「共有PNGを作成」で画像ファイルを共有できます。")


def open_folder(directory):
    directory=str(Path(directory).resolve())
    if sys.platform=="win32":
        os.startfile(directory)
    else:
        program="open" if sys.platform=="darwin" else "xdg-open"
        subprocess.Popen([program,directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


class ShareControls:
    def __init__(self,parent,figure,metadata,directory,status,before=None,canvas=None):
        from tkinter import messagebox,ttk
        self.figure,self.metadata,self.directory,self.status=figure,metadata,directory,status
        self.last_path=None
        self.frame=ttk.Frame(parent,padding=4)
        options=dict(fill="x")
        if before is not None:options["before"]=before
        self.frame.pack(**options)
        self.root=self.frame.winfo_toplevel()
        ttk.Button(self.frame,text="画像をコピー",command=self.copy).pack(side="left",padx=3)
        ttk.Button(self.frame,text="共有PNGを作成・フォルダを開く",command=self.create_file).pack(side="left",padx=3)
        ttk.Label(self.frame,text="コピー後に貼り付け / PNGはファイル一覧からドラッグ").pack(side="left",padx=5)
        if canvas is not None:
            widget=canvas.get_tk_widget()
            widget.bind("<Button-1>",lambda _:widget.focus_set(),add="+")
            widget.bind("<Control-c>",lambda _:(self.copy(),"break")[1])

    def _valid(self):
        from tkinter import messagebox
        if not self.figure().axes:
            messagebox.showinfo("画像の共有","先に表示する図を選択してください")
            return False
        return True

    def copy(self):
        from tkinter import messagebox
        if not self._valid():return
        try:
            backend=copy_image(figure_png(self.figure()),self.root)
            self.status("画像をコピーしました。アプリを開いたまま、共有先の入力欄へ貼り付けてください。")
        except Exception as error:
            self.status("画像コピーを使用できません。共有PNGで共有できます。")
            messagebox.showinfo("画像コピー",str(error)+"\n「共有PNGを作成・フォルダを開く」も使用できます。")

    def create_file(self):
        from tkinter import messagebox
        if not self._valid():return
        try:
            self.last_path=save_share_image(self.figure(),self.directory(),self.metadata())
            self.status("共有PNGを保存しました: "+str(self.last_path))
            try:open_folder(self.last_path.parent)
            except OSError:
                messagebox.showinfo("共有PNG",str(self.last_path))
        except Exception as error:messagebox.showerror("共有PNG",str(error))
