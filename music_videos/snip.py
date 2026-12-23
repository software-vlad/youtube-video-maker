import argparse
import subprocess
import sys


def snip_mp3(input_file, output_file, start_time, end_time):
  """Snips an MP3 file from start_time to end_time using ffmpeg."""
  # Build the ffmpeg command
  # -ss: start time, -to: end time, -c copy: fast stream copy without re-encoding
  cmd = [
      "ffmpeg",
      "-i",
      input_file,
      "-ss",
      start_time,
      "-to",
      end_time,
      "-c",
      "copy",
      output_file,
  ]

  try:
    print(f"Snipping '{input_file}' from {start_time} to {end_time}...")
    subprocess.run(cmd, check=True)
    print(f"Success! Saved to '{output_file}'")
  except subprocess.CalledProcessError as e:
    print(f"An error occurred while running ffmpeg: {e}")
  except FileNotFoundError:
    print(
        "Error: 'ffmpeg' is not installed or not found in your system PATH."
        " Please install it."
    )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Snip/Trim an MP3 file from start to finish using arguments."
  )
  parser.add_argument("input", type=str, help="Path to the input MP3 file")
  parser.add_argument("output", type=str, help="Path to the output MP3 file")
  parser.add_argument(
      "start",
      type=str,
      help="Start time (Format: HH:MM:SS, MM:SS, or total seconds e.g., 45)",
  )
  parser.add_argument(
      "end",
      type=str,
      help="End time (Format: HH:MM:SS, MM:SS, or total seconds e.g., 1:30)",
  )

  args = parser.parse_args()

  snip_mp3(args.input, args.output, args.start, args.end)
