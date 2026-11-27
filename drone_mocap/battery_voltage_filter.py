"""Cached voltage evidence only; no device operations or renewed timestamps."""
from collections import deque
import math
from statistics import median
import threading


class BatteryVoltageFilter:
    def __init__(self, *, threshold_v=3., confirmation_s=.20):
        self.threshold_v, self.confirmation_s = threshold_v, confirmation_s
        self.samples = deque(maxlen=5)
        self.generation = None
        self.low_since = None
        self.lock = threading.RLock()

    def observe(self, *, voltage_v, received_at, firmware_ms, generation, now, fresh=True):
        """Requires received values; produces evidence, never readiness or output.

        Confirmation advances on distinct firmware samples, not host polling.
        Disconnect/restart/missing data cannot produce confirmed-good evidence.
        """
        with self.lock:
            valid = (fresh and generation is not None and isinstance(firmware_ms,int)
                     and all(isinstance(v,(int,float)) and not isinstance(v,bool)
                             and math.isfinite(v) for v in (voltage_v,received_at,now))
                     and voltage_v > 0 and received_at <= now)
            if not valid:
                self.samples.clear(); self.low_since=None
                return {'valid':False,'state':'invalid','confirmed_low':False}
            if generation != self.generation:
                self.samples.clear(); self.low_since=None; self.generation=generation
            new = not self.samples or firmware_ms != self.samples[-1][2]
            if new:
                if self.samples and (received_at <= self.samples[-1][0]
                        or (firmware_ms-self.samples[-1][2]) % (1<<24) >= 1<<23):
                    self.samples.clear(); self.low_since=None
                if self.samples and received_at-self.samples[-1][0] > .35:
                    self.samples.clear(); self.low_since=None
                while self.samples and received_at-self.samples[0][0] > .60:
                    self.samples.popleft()
                self.samples.append((received_at,voltage_v,firmware_ms))
            filtered=median(s[1] for s in self.samples)
            span=self.samples[-1][0]-self.samples[0][0]
            ready=len(self.samples)>=3 and span>=.15
            low=ready and filtered<=self.threshold_v
            if new:
                if not low:self.low_since=None
                elif self.low_since is None:self.low_since=received_at
            low_span=0. if self.low_since is None else self.samples[-1][0]-self.low_since
            confirmed=bool(low and low_span+1e-9>=self.confirmation_s)
            return {'valid':True,'state':'confirmed_low' if confirmed else 'pending_low' if low
                    else 'transient_low' if voltage_v<=self.threshold_v else 'normal' if ready else 'warming',
                    'raw_v':voltage_v,'median_v':filtered,'sample_count':len(self.samples),
                    'sample_span_s':span,'low_span_s':low_span,'confirmed_low':confirmed,
                    'threshold_v':self.threshold_v,'confirmation_s':self.confirmation_s,
                    'sample_receive_s':[s[0] for s in self.samples],
                    'sample_firmware_ms':[s[2] for s in self.samples],
                    'connection_generation':generation}
