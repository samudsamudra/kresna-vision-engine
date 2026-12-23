import time
from threading import Event
from types import SimpleNamespace
import numpy as np
import pytest
from kresna.config import Config
from kresna.capture import CameraWorker, Frame, open_capture
from kresna.vision import VisionEngine, resolve_device

URL = 'rtsp://admin:dummy@127.0.0.1:554/ch1/main'

def cfg(**kw):
    return Config(URL, retry_min=.01, retry_max=.03, **kw)

@pytest.mark.parametrize('url',['','http://example.com','rtsp://admin:PASSWORD@localhost','rtsp://host:invalid/'])
def test_bad_url(url):
    with pytest.raises(ValueError): Config(url)

def test_secret_repr():
    assert 'dummy' not in repr(cfg())

def test_bad_settings():
    with pytest.raises(ValueError): cfg(conf=0)
    with pytest.raises(ValueError): cfg(imgsz=31)
    with pytest.raises(ValueError): cfg(device='gpu')

def test_device():
    no = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    yes = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert resolve_device('auto',no)=='cpu'
    assert resolve_device('auto',yes)==0
    assert resolve_device('cpu',yes)=='cpu'
    assert resolve_device('cuda',no)=='cpu'

class FakeCapture:
    def __init__(self, opened=True, limit=9999):
        self.opened,self.limit,self.n,self.released = opened,limit,0,False
    def isOpened(self): return self.opened
    def read(self):
        time.sleep(.003)
        self.n += 1
        return (True,np.zeros((8,8,3),dtype=np.uint8)) if self.n<=self.limit else (False,None)
    def release(self): self.released=True

def test_worker_reconnect_and_latest():
    caps=[]
    def factory(_):
        c=FakeCapture(opened=bool(caps),limit=2 if len(caps)==1 else 9999)
        caps.append(c)
        return c
    with CameraWorker(cfg(),factory) as w:
        deadline=time.monotonic()+2
        packet=None
        while time.monotonic()<deadline:
            packet=w.next_frame(timeout=.03)
            if packet and packet.session>=2: break
        assert packet and packet.session==2
        assert w.status().failures>=2
        time.sleep(.04)
        newer=w.next_frame(after=packet.sequence)
        assert newer.sequence>packet.sequence+1
    assert w.status().state=='stopped'
    assert all(c.released for c in caps)

def test_disconnected_frame_cleared():
    c=FakeCapture(limit=1)
    with CameraWorker(Config(URL,retry_min=.5,retry_max=.5),lambda _:c) as w:
        assert w.next_frame(timeout=.2) is not None
        deadline=time.monotonic()+1
        while w.status().state!='retrying' and time.monotonic()<deadline: time.sleep(.002)
        assert w.status().state=='retrying'
        assert w.next_frame(timeout=.01) is None

def test_stale_frame_rejected():
    gate=Event()
    class Slow(FakeCapture):
        def read(self):
            if self.n: gate.wait(1)
            return super().read()
    with CameraWorker(cfg(max_age=.02),lambda _:Slow()) as w:
        try:
            assert w.next_frame(timeout=.2)
            time.sleep(.04)
            assert w.next_frame(timeout=.01) is None
        finally: gate.set()

@pytest.mark.parametrize('mode,expected_models',[('detect',1),('track',2)])
def test_vision_sessions(mode,expected_models):
    models=[]
    calls=[]
    class Boxes:
        id=[1,2]
        def __len__(self): return 2
    class Model:
        def predict(self,**kw):
            calls.append(kw)
            return [SimpleNamespace(boxes=Boxes(),plot=lambda:kw['source'])]
        track=predict
    def factory(_):
        models.append(Model()); return models[-1]
    v=VisionEngine(cfg(),mode,factory,device='cpu')
    for seq,session in [(1,1),(2,1),(3,2)]:
        r=v.process(Frame(seq,session,time.monotonic(),np.zeros((8,8,3))))
        assert (r.persons,r.tracked)==(2,2)
    assert len(models)==expected_models
    assert calls[0]['classes']==[0]
    assert ('persist' in calls[0])==(mode=='track')
    if mode=='track': assert calls[0]['tracker']=='bytetrack.yaml'

def test_real_opencv_local_video(tmp_path):
    import cv2
    path=str(tmp_path/'sample.avi')
    writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'MJPG'),10,(32,32))
    assert writer.isOpened()
    for i in range(4): writer.write(np.full((32,32,3),i*40,np.uint8))
    writer.release()
    # The same FFmpeg capture factory and timeout flags, with a local test file.
    cap=open_capture(Config('', video=tmp_path/'sample.avi', open_ms=1000, read_ms=1000))
    try:
        assert cap.isOpened()
        ok, frame=cap.read()
        assert ok and frame.shape==(32,32,3)
    finally: cap.release()
