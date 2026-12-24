def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser(description='KRESNA Research Studio (optional PySide6 interface)')
    parser.add_argument('--fusion-package', help='Trusted external experiment/kresna/fusion directory; executes local code')
    parser.add_argument('--model', help='Existing trusted local YOLO .pt file')
    parser.add_argument('--pose-model', help='Existing trusted human pose .pt file')
    args = parser.parse_args()
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        parser.error('Install requirements-studio.txt in the KRESNA environment.')
    from ..observability import protect_native_logging
    protect_native_logging()
    from .fusion import load_fusion
    from .app import StudioWindow
    try:
        fusion = load_fusion(args.fusion_package)
    except Exception:
        parser.error('Could not load the trusted fusion package. Omit --fusion-package to use stable vision only.')
    app = QApplication([sys.argv[0]])
    app.setApplicationName('KRESNA Research Studio')
    window = StudioWindow(fusion, args.model, args.pose_model)
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
