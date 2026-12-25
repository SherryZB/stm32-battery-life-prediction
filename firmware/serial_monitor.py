# -*- coding: utf-8 -*-
"""读取 STM32 电池端侧 demo 的串口输出（CP2104 / CP210x，115200 8N1）。

用法:
  python firmware/serial_monitor.py            # 自动找 CP210x（VID 10C4, PID EA60）
  python firmware/serial_monitor.py --port COM3 --seconds 8
  python firmware/serial_monitor.py --list
输出会逐行打印并同时保存到 firmware/serial_capture_<时间>.txt
"""
import argparse
import glob
import os
import sys
import time

import serial
import serial.tools.list_ports

ROOT = os.path.dirname(os.path.abspath(__file__))


def pick_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if (p.vid, p.pid) == (0x10C4, 0xEA60) or "CP210" in (p.description or ""):
            return p.device, p.description
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for p in serial.tools.list_ports.comports():
            print(p.device, "|", p.description, "|", p.hwid)
        return

    port = args.port
    if not port:
        port, desc = pick_port()
        if not port:
            print("没有找到 CP210x 串口。请确认: Type-C 已插到 PC、驱动已装；或用 --list 查看后 --port 指定。")
            sys.exit(1)
        print("auto-detected:", port, "|", desc)
    ser = serial.Serial(port, 115200, timeout=0.3)
    print("listening on", port, "115200 8N1 ...  Ctrl+C to stop")
    out_path = os.path.join(ROOT, time.strftime("serial_capture_%Y%m%d_%H%M%S.txt"))
    t0 = time.time()
    buf = ""
    lines = []
    try:
        while time.time() - t0 < args.seconds:
            data = ser.read(512)
            if not data:
                continue
            buf += data.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.rstrip("\r")
                print(line)
                lines.append(line)
                if line.startswith("DONE"):
                    time.sleep(0.2)
                    raise SystemExit
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        ser.close()
        if lines:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            print("saved:", out_path)


if __name__ == "__main__":
    main()
