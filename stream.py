"""
Note: on Linux you need to run this as well: apt-get install portaudio19-dev

pip install -U kokoro-onnx sounddevice

wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
python examples/with_stream.py
"""

import asyncio

import sounddevice as sd
import numpy as np
import sys

from kokoro_onnx import Kokoro

import time
import math


def format_elapsed_time_mmss(elapsed_seconds):
    """
    Formats elapsed time into mm:ss.mmm, only including the mm part if needed.
    """

    # If time is less than 60 seconds, display only seconds with milliseconds
    if elapsed_seconds < 60:
        return f"{elapsed_seconds:.3f}s"

    # --- Time is 60 seconds or more (requires mm:ss.mmm format) ---

    # Calculate total seconds and milliseconds
    total_milliseconds = int(round(elapsed_seconds * 1000))
    milliseconds = total_milliseconds % 1000
    total_seconds = total_milliseconds // 1000

    # Extract minutes and seconds
    seconds = total_seconds % 60
    minutes = total_seconds // 60 # No need to worry about hours

    # Construct the mm:ss.mmm string
    # We use :02d for zero-padding the minutes and seconds
    time_str = f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

    return time_str

fn = '/Volumes/T7/calibre/Daphne du Maurier/After Midnight_ Thirteen Tales for the Dark Hours (9188)/After Midnight_ Thirteen Tales for the Dar - Daphne du Maurier.txt'
fn = '../Downloads/ch1.txt'

if len(sys.argv) > 1:
    fn = sys.argv[1]

with open(fn, 'r') as file:
    text = file.read()

# text = '''The AI boom is visible from orbit. Satellite photos of New Carlisle, Indiana, show greenish splotches of farmland transformed into unmistakable industrial parks in less than a year’s time. There are seven rectangular data centers there, with 23 more on the way.'''

async def main():
    print('loading models...')
    start = time.perf_counter()
    kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    v1: np.ndarray = kokoro.get_voice_style("am_liam")
    v2: np.ndarray = kokoro.get_voice_style("am_eric")
    blend = np.add(v1 * (90 / 100), v2 * (10 / 100))

    print('making streams...')
    stream = kokoro.create_stream(
        text,
        voice=blend,  # "am_liam",
        # voice="af_bella",
        speed=0.8,
        lang="en-us",
    )

    print('streaming...')
    count = 0
    async for samples, sample_rate in stream:
        count += 1
        print(f"Playing audio stream ({count})...")
        sd.play(samples, sample_rate)
        end = time.perf_counter()
        elapsed_time = end - start
        s = format_elapsed_time_mmss(elapsed_time)
        print(f"Elapsed time: {s}")
        sd.wait()

asyncio.run(main())
