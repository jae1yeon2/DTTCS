"""Calibration job progress. No camera, connection or candidate-apply actions."""
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import uuid


class CalibrationComputeProgress:
    def __init__(self, root=None, clock=time.monotonic):
        self.root = None if root is None else Path(root)
        self.clock = clock
        self.lock = threading.RLock()
        self.busy = False
        self.state = 'idle'
        self.stage = 'waiting'
        self.job_id = None
        self.started = self.updated = None
        self.finished = None
        self.completed = set()
        self.total = 0
        self.metrics = {}
        self.resources = {}
        self.events = deque(maxlen=80)
        self.directory = None

    def begin(self, cameras, session_id):
        with self.lock:
            if self.busy:
                raise RuntimeError('calibration calculation is already running')
            self.busy, self.state, self.stage = True, 'running', 'queued'
            self.started = self.updated = self.clock()
            self.finished = None
            self.job_id = datetime.now().strftime('calibration_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
            self.completed.clear()
            # resources + cameras + board poses + pair visits + joint + quality + save
            self.total = 5 + len(cameras) + len(cameras)*(len(cameras)-1)//2
            self.metrics = {'session_id':session_id}
            self.resources = {'camera_paused':False,'preview_paused':False}
            self.events.clear()
            self.directory = None if self.root is None else self.root/'artifacts/calibration_jobs'/self.job_id
            if self.directory is not None:
                self.directory.mkdir(parents=True, exist_ok=False)
            self.emit({'stage':'queued','message':'계산 버튼 요청 수신 · 저장 관측 준비'})

    def emit(self, event):
        with self.lock:
            if not self.busy:
                return
            stage = str(event['stage'])
            self.stage, self.updated = stage, self.clock()
            token = {'resources_paused':'resources', 'board_poses_prepared':'poses',
                     'joint_refinement_completed':'joint', 'quality_completed':'quality',
                     'candidate_saved':'save'}.get(stage)
            if stage == 'intrinsic_completed': token = 'intrinsic:'+event['camera_id']
            if stage == 'extrinsic_processed': token = 'pair:'+event['pair_id']
            if token: self.completed.add(token)
            self.metrics.update({k:v for k,v in event.items() if k != 'stage'})
            record = {'time':datetime.now().astimezone().isoformat(timespec='seconds'),
                      'elapsed_s':round(self.updated-self.started,3), **event}
            self.events.append(record)
            if self.directory is not None:
                with (self.directory/'events.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')
                self._persist()

    def finish(self, error=None):
        with self.lock:
            self.emit({'stage':'failed' if error else 'completed',
                       'message':str(error) if error else '계산 완료 · 후보 검토 대기'})
            self.busy = False
            self.state = 'failed' if error else 'completed'
            self.finished = self.clock()
            self._persist()

    def snapshot(self):
        with self.lock:
            now = self.clock()
            percent = int(100*len(self.completed)/max(1,self.total))
            return {'job_id':self.job_id,'busy':self.busy,'state':self.state,'stage':self.stage,
                    'percent':100 if self.state=='completed' else min(99,percent),
                    'progress_basis':'completed_stages_not_elapsed_time',
                    'completed_steps':len(self.completed),'total_steps':self.total,
                    'elapsed_s':round((self.finished if self.finished is not None else now)-self.started,1) if self.started is not None else 0.,
                    'last_update_age_s':round(now-self.updated,1) if self.updated is not None else None,
                    'metrics':dict(self.metrics),'resources':dict(self.resources),
                    'events':list(self.events),
                    'log_file':None if self.directory is None else str(self.directory/'events.jsonl')}

    def _persist(self):
        if self.directory is not None:
            path=self.directory/'status.json'
            temporary=path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(self.snapshot(),ensure_ascii=False,default=str),encoding='utf-8')
            temporary.replace(path)
