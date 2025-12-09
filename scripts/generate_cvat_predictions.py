#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate CVAT 1.1 XML annotations from YOLO+ByteTrack predictions.

Workflow:
1. Create CVAT task with video(s) - no annotations
2. Run this script on same video(s) → generates CVAT XML
3. Import XML into CVAT task (Upload Annotations → CVAT 1.1)
4. Correct annotations in CVAT
5. Export corrected annotations

Usage:
  # Single video
  python generate_cvat_predictions.py --video path/to/video.mp4

  # Multiple videos (folder)
  python generate_cvat_predictions.py --input-dir path/to/videos/

  # With custom model and confidence
  python generate_cvat_predictions.py --input-dir videos/ --model runs/best.pt --conf 0.3
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
from datetime import datetime
import argparse
import xml.etree.ElementTree as ET
from xml.dom import minidom
from collections import defaultdict

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}  # lowercase only

# Class mapping (adjust if your model uses different order)
CLASS_NAMES = {
    0: "Helicopter",
    1: "Aircraft",
    2: "Skydiver",
    3: "Canopy"
}


def get_video_files(input_path: Path):
    """Returns list of video files from path (file or directory)"""
    if input_path.is_file():
        return [input_path]
    
    # Case-insensitive matching (works on Windows)
    video_files = [
        p for p in input_path.iterdir() 
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(video_files)


def create_cvat_xml(tracks_data: dict, video_name: str, frame_count: int, 
                    width: int, height: int, class_names: dict) -> str:
    """
    Creates CVAT 1.1 XML string from tracking data.
    
    tracks_data: {track_id: [(frame, x1, y1, x2, y2, conf, class_id), ...]}
    """
    
    # Root element
    annotations = ET.Element("annotations")
    
    # Version
    version = ET.SubElement(annotations, "version")
    version.text = "1.1"
    
    # Meta section
    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    
    # Task info
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = video_name
    ET.SubElement(task, "size").text = str(frame_count)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "flipped").text = "False"
    
    # Labels
    labels_elem = ET.SubElement(task, "labels")
    unique_classes = set()
    for track_boxes in tracks_data.values():
        for box in track_boxes:
            unique_classes.add(box[6])  # class_id
    
    for cls_id in sorted(unique_classes):
        label = ET.SubElement(labels_elem, "label")
        ET.SubElement(label, "name").text = class_names.get(cls_id, f"class_{cls_id}")
        ET.SubElement(label, "type").text = "rectangle"
    
    # Original size
    original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(width)
    ET.SubElement(original_size, "height").text = str(height)
    
    # Tracks
    for track_id, boxes in sorted(tracks_data.items()):
        if not boxes:
            continue
        
        # Determine track label from most common class
        class_counts = defaultdict(int)
        for box in boxes:
            class_counts[box[6]] += 1
        track_class = max(class_counts, key=class_counts.get)
        track_label = class_names.get(track_class, f"class_{track_class}")
        
        track_elem = ET.Element("track")
        track_elem.set("id", str(track_id))
        track_elem.set("label", track_label)
        track_elem.set("source", "auto")
        
        # Sort boxes by frame
        boxes_sorted = sorted(boxes, key=lambda x: x[0])
        
        # Get frame range for this track
        first_frame = boxes_sorted[0][0]
        last_frame = boxes_sorted[-1][0]
        
        # Create box elements
        frames_with_boxes = {b[0] for b in boxes_sorted}
        
        for box in boxes_sorted:
            frame, x1, y1, x2, y2, conf, cls_id = box
            
            box_elem = ET.SubElement(track_elem, "box")
            box_elem.set("frame", str(frame))
            box_elem.set("outside", "0")
            box_elem.set("occluded", "0")
            box_elem.set("keyframe", "1")  # All predicted frames are keyframes
            box_elem.set("xtl", f"{x1:.2f}")
            box_elem.set("ytl", f"{y1:.2f}")
            box_elem.set("xbr", f"{x2:.2f}")
            box_elem.set("ybr", f"{y2:.2f}")
            box_elem.set("z_order", "0")
        
        # Add "outside" box after last detection to end track
        if last_frame < frame_count - 1:
            outside_box = ET.SubElement(track_elem, "box")
            outside_box.set("frame", str(last_frame + 1))
            outside_box.set("outside", "1")
            outside_box.set("occluded", "0")
            outside_box.set("keyframe", "1")
            # Use last known position
            outside_box.set("xtl", f"{boxes_sorted[-1][1]:.2f}")
            outside_box.set("ytl", f"{boxes_sorted[-1][2]:.2f}")
            outside_box.set("xbr", f"{boxes_sorted[-1][3]:.2f}")
            outside_box.set("ybr", f"{boxes_sorted[-1][4]:.2f}")
            outside_box.set("z_order", "0")
        
        annotations.append(track_elem)
    
    # Pretty print
    xml_str = ET.tostring(annotations, encoding='unicode')
    dom = minidom.parseString(xml_str)
    return dom.toprettyxml(indent="  ")


def process_video(video_path: Path, model: YOLO, output_dir: Path, 
                  conf_threshold: float, class_names: dict) -> bool:
    """Process a single video and generate CVAT XML"""
    
    video_name = video_path.stem
    print(f"\n{'='*60}")
    print(f"🎬 Processing: {video_name}")
    print(f"{'='*60}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   Resolution: {width}x{height} @ {fps:.2f} FPS")
    print(f"   Frames: {total_frames}")
    
    # Track data: {track_id: [(frame, x1, y1, x2, y2, conf, class_id), ...]}
    tracks_data = defaultdict(list)
    
    frame_id = 0
    start_time = datetime.now()
    
    print(f"🚀 Running YOLO+ByteTrack...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run tracking
        results = model.track(
            source=frame,
            tracker='bytetrack.yaml',
            conf=conf_threshold,
            persist=True,
            verbose=False
        )
        
        # Extract tracking data
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confidences, class_ids):
                x1, y1, x2, y2 = box
                tracks_data[track_id].append((frame_id, x1, y1, x2, y2, conf, cls_id))
        
        frame_id += 1
        
        # Progress
        if frame_id % 100 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            fps_proc = frame_id / elapsed if elapsed > 0 else 0
            print(f"   Frame {frame_id}/{total_frames} ({100*frame_id/total_frames:.1f}%) | {fps_proc:.1f} FPS")
    
    cap.release()
    
    # Generate CVAT XML
    print(f"\n📝 Generating CVAT XML...")
    xml_content = create_cvat_xml(tracks_data, video_name, total_frames, width, height, class_names)
    
    # Save XML
    xml_path = output_dir / f"{video_name}_cvat.xml"
    with open(xml_path, 'w', encoding='utf-8') as f:
        f.write(xml_content)
    
    processing_time = (datetime.now() - start_time).total_seconds()
    
    print(f"\n✅ Done!")
    print(f"   Tracks found: {len(tracks_data)}")
    print(f"   Processing time: {processing_time:.1f}s")
    print(f"   Output: {xml_path.name}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Generate CVAT 1.1 XML from YOLO+ByteTrack predictions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single video
  python generate_cvat_predictions.py --video video.mp4

  # Folder with videos
  python generate_cvat_predictions.py --input-dir videos/

  # Custom model and confidence
  python generate_cvat_predictions.py --input-dir videos/ --model runs/best.pt --conf 0.3

CVAT Import:
  1. Create task in CVAT with your video(s)
  2. Run this script on the same video(s)
  3. In CVAT: Actions → Upload Annotations → CVAT 1.1 → Select XML
  4. Correct annotations and export
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--video', type=str, help='Path to single video file')
    input_group.add_argument('--input-dir', type=str, help='Path to folder with videos')
    
    parser.add_argument('--model', type=str, default='runs/first_yolo11/weights/best.pt',
                        help='Path to YOLO model (default: runs/first_yolo11/weights/best.pt)')
    parser.add_argument('--output-dir', type=str, default='cvat_predictions',
                        help='Output directory for XML files (default: cvat_predictions)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold (default: 0.25)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Process only first N videos')
    
    args = parser.parse_args()
    
    # Determine input path
    if args.video:
        input_path = Path(args.video)
        if not input_path.exists():
            print(f"❌ Video not found: {input_path}")
            return
    else:
        input_path = Path(args.input_dir)
        if not input_path.exists():
            print(f"❌ Directory not found: {input_path}")
            return
    
    # Get video files
    video_files = get_video_files(input_path)
    if not video_files:
        print(f"❌ No videos found in: {input_path}")
        return
    
    # Apply limit
    if args.limit and args.limit > 0:
        video_files = video_files[:args.limit]
    
    print(f"\n{'='*60}")
    print(f"🎬 CVAT Prediction Generator")
    print(f"{'='*60}")
    print(f"   Videos: {len(video_files)}")
    print(f"   Model: {args.model}")
    print(f"   Confidence: {args.conf}")
    
    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"\n❌ Model not found: {model_path}")
        return
    
    print(f"\n📦 Loading model...")
    model = YOLO(str(model_path))
    
    # Get class names from model if available
    class_names = CLASS_NAMES.copy()
    if hasattr(model, 'names') and model.names:
        class_names = {int(k): v for k, v in model.names.items()}
        print(f"   Classes: {list(class_names.values())}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"   Output: {output_dir.absolute()}")
    
    # Process videos
    successful = 0
    failed = 0
    
    for video_path in video_files:
        try:
            if process_video(video_path, model, output_dir, args.conf, class_names):
                successful += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Error processing {video_path.name}: {e}")
            failed += 1
    
    # Summary
    print(f"\n{'='*60}")
    print(f"📊 SUMMARY")
    print(f"{'='*60}")
    print(f"   Successful: {successful}/{len(video_files)}")
    print(f"   Failed: {failed}/{len(video_files)}")
    print(f"\n📁 XML files saved to: {output_dir.absolute()}")
    print(f"\n📋 Next steps:")
    print(f"   1. Create CVAT task with your video(s)")
    print(f"   2. Actions → Upload Annotations → CVAT 1.1")
    print(f"   3. Select the generated XML file")
    print(f"   4. Correct annotations in CVAT")
    print(f"   5. Export as 'YOLO 1.1' for training")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()