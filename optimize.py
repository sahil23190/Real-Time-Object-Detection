from ultralytics import YOLO

def export_model():
    # Load model
    model = YOLO('yolov8n.pt')

    # Export to ONNX (Open Neural Network Exchange) format
    # This is a form of optimization for faster inference across different hardware
    print("Exporting model to ONNX format for optimization...")
    success = model.export(format='onnx')
    
    if success:
        print(f"Model exported successfully: {success}")
    else:
        print("Export failed.")

if __name__ == "__main__":
    export_model()
