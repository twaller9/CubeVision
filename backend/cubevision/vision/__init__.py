"""Vision pipeline: one POV frame -> colours of every visible sticker.

    frame ─► stage 1 (YOLO detect: cube box) ─► square crop
          ─► stage 2 (YOLO pose: one instance per face, 16 lattice keypoints)
          ─► geometry (homography per face, unwarp from the full-res frame, 9 patches)
          ─► colour CNN (W Y R O G B + occluded) ─► scheme-aware decoding ─► contract dicts

Use it in the server with  CUBEVISION_VISION=cubevision.vision.plugin:CubeVisionPlugin
"""
