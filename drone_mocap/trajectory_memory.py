"""Bounded, address-matched MEM transfer; the existing BLE scheduler owns writes.

At most three requests await firmware replies; a timeout drains to serial
recovery for the rest of this transfer. Writes finish before full readback.
14-byte writes and 12-byte reads fit single BLE packets in both directions.
Requires an already connected memory port. Never opens a link or starts motors.
"""
import struct
import threading
import time
from collections import deque
from copy import deepcopy


def transfer_trajectory(cf, mem_id, raw, *, window=3, timeout_s=1.5,
                        clock=time.monotonic, wait=None,
                        write_chunk_bytes=14, read_chunk_bytes=12):
    from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
    if not 1 <= window <= 3:
        raise ValueError('trajectory MEM window must be 1..3')
    # cflib CRTPPacket.MAX_DATA_SIZE=30 (header is separate). MEM request
    # overhead is 5 bytes; the read response overhead is 6 bytes.
    if not 1 <= write_chunk_bytes <= 25 or not 1 <= read_chunk_bytes <= 24:
        raise ValueError('MEM chunks exceed CRTP payload size')
    wake = threading.Event()
    wait = wake.wait if wait is None else wait
    lock = threading.Lock()
    pending = {}
    active_window = window
    stats = {'window': window, 'max_pending': 0, 'requests': 0, 'retries': 0,
             'write_chunk_bytes': write_chunk_bytes, 'read_chunk_bytes': read_chunk_bytes, 'transactions': [],
             'attempts': [], 'fallbacks': [], 'ignored_replies': 0,
             'started_at_s': clock()}

    def callback(packet):
        data = bytes(packet.data)
        if len(data) < 6 or data[0] != mem_id:
            return
        key = (packet.channel, struct.unpack_from('<I', data, 1)[0])
        with lock:
            item = pending.get(key)
            if item is None or item.get('reply') is not None:
                stats['ignored_replies'] += 1
                return
            item['reply'] = data
            item['reply_at_s'] = clock()
            item['attempt_trace']['reply_at_s'] = item['reply_at_s']
            item['attempt_trace']['reply_hex'] = data.hex()
        wake.set()

    def send(item):
        packet = CRTPPacket()
        packet.set_header(CRTPPort.MEM, item['channel'])
        packet.data = (struct.pack('<BI', mem_id, item['address']) + item['data']
                       if item['channel'] == 2 else
                       struct.pack('<BIB', mem_id, item['address'], item['length']))
        item['attempts'] += 1
        item['sent_at_s'] = clock()
        stats['requests'] += 1
        trace = {k: item[k] for k in ('channel','address','length','attempts','sent_at_s')}
        trace['request_hex'] = bytes(packet.data).hex()
        item['attempt_trace'] = trace
        stats['attempts'].append(trace)
        cf.send_packet(packet)
        item['write_return_s'] = clock()
        trace['write_return_s'] = item['write_return_s']

    def phase(channel, chunks):
        nonlocal active_window
        started = clock()
        completed = {}
        queue = deque(dict(channel=channel, address=address, data=data, length=length,
                           attempts=0, reply=None) for address,data,length in chunks)
        while pending or queue:
            while len(pending) < active_window and queue:
                item = queue.popleft()
                if item['attempts'] >= 3:
                    raise TimeoutError(f'trajectory MEM channel {channel} address {item["address"]} timed out')
                item['reply'] = None
                with lock:
                    pending[(channel,item['address'])] = item
                stats['max_pending'] = max(stats['max_pending'], len(pending))
                if item['attempts']:
                    stats['retries'] += 1
                send(item)
            wake.clear()
            for key, item in list(pending.items()):
                with lock:
                    reply = item['reply']
                if reply is not None:
                    if reply[5] != 0:
                        raise RuntimeError(f"trajectory MEM status {reply[5]} at {item['address']}")
                    if channel == 1 and len(reply[6:]) != item['length']:
                        raise RuntimeError(f"trajectory MEM short read at {item['address']}")
                    completed[item['address']] = reply[6:]
                    stats['transactions'].append({k: item[k] for k in (
                        'channel','address','length','attempts','sent_at_s','write_return_s','reply_at_s')})
                    with lock:
                        pending.pop(key)
                elif clock() - item['write_return_s'] >= timeout_s:
                    if active_window > 1:
                        # Stop adding load and retry unresolved addresses one
                        # at a time. Already verified chunks are not repeated.
                        # Late replies remain safe: writes repeat identical
                        # bytes and complete readback is still mandatory.
                        with lock:
                            unresolved = []
                            for old_key, old in list(pending.items()):
                                if old['reply'] is None:
                                    unresolved.append(old)
                                    pending.pop(old_key)
                            queue.extendleft(reversed(unresolved))
                        active_window = 1
                        stats['fallbacks'].append({'at_s': clock(), 'channel': channel,
                            'address': item['address'], 'from_window': window,
                            'to_window': 1, 'reason': 'reply_timeout'})
                        break
                    if item['attempts'] >= 3:
                        raise TimeoutError(f'trajectory MEM channel {channel} address {item["address"]} timed out')
                    stats['retries'] += 1
                    send(item)
            if pending and (not queue or len(pending) >= active_window):
                # Short bounded waits handle replies without busy polling.
                wait(min(.05, max(0, min(x['write_return_s'] + timeout_s - clock()
                                        for x in pending.values()))))
        stats['write_elapsed_s' if channel == 2 else 'read_elapsed_s'] = clock()-started
        return b''.join(completed[key] for key in sorted(completed))

    cf.add_port_callback(CRTPPort.MEM, callback)
    try:
        phase(2, [(i, raw[i:i+write_chunk_bytes], len(raw[i:i+write_chunk_bytes]))
                  for i in range(0,len(raw),write_chunk_bytes)])
        observed = phase(1, [(i, b'', min(read_chunk_bytes,len(raw)-i))
                             for i in range(0,len(raw),read_chunk_bytes)])
        stats['complete'] = True
    except Exception as exc:
        stats['complete'] = False
        stats['error'] = f'{type(exc).__name__}: {exc}'
        stats['ended_at_s'] = clock()
        stats['final_window'] = active_window
        exc.transfer_evidence = deepcopy(stats)
        raise
    finally:
        cf.remove_port_callback(CRTPPort.MEM, callback)
    stats['ended_at_s'] = clock()
    stats['final_window'] = active_window
    return observed, stats
