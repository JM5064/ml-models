"""Works for macOS only
Usage: python models/caffeinate.py 'path/to/python_file.py' --alarm [True/False]
"""

import subprocess
import argparse
import numpy as np
import sounddevice as sd


def caffeinate(path, m):
    # Prevent system from sleeping
    caffeinate_process = subprocess.Popen(['caffeinate', '-dimsu'])

    # Execute python file
    execute_file(path, m)

    # Release once python process terminates
    caffeinate_process.terminate()


def alarm(path, m):
    # Prevent system from sleeping
    caffeinate_process = subprocess.Popen(['caffeinate', '-dimsu'])

    return_code = execute_file(path, m)

    # Play alarm sound if process crashed
    if return_code != 0:
        play_scale(iterations=10)
    
    # Release once python process terminates
    caffeinate_process.terminate()


def play_sound(frequency, duration):
    sample_rate = 44100

    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio_array = 0.5 * np.sin(2 * np.pi * frequency * t)

    sd.play(audio_array, sample_rate)
    sd.wait()


def play_scale(iterations):
    loop = [440, 493.88, 554.37, 587.33, 659.25, 587.33, 554.37, 493.88]

    for _ in range(iterations):
        for frequency in loop:
            play_sound(frequency=frequency, duration=0.1)

    play_sound(frequency=440, duration=1)
    play_sound(frequency=880, duration=0.25)
    

def execute_file(path, m):
    if m:
        # Remove the .py and replace all '/' in path with '.' 
        path = path.replace('.py', '')
        path = path.replace('/', '.')

        process = subprocess.run(['python', '-m', path])
    else:
        process = subprocess.run(['python', path])

    return process.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="hello there")

    parser.add_argument("path", type=str, help="Path to python file to run")
    parser.add_argument("-a", '--alarm', type=bool, default=False, help="Run in alarm mode")
    parser.add_argument("-m", type=bool, default=True, help="Declares whether to run python process as module")

    args = parser.parse_args()

    path = args.path
    if len(path) <=3: raise FileNotFoundError("Invalid path")

    if args.alarm:
        alarm(path, args.m)
    else:
        caffeinate(path, args.m)

    print("Process ended")
