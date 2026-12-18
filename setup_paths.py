#!/usr/bin/env python3
"""
RefSplat 프로젝트 경로 설정 스크립트
이 파일을 import하면 자동으로 필요한 경로들이 설정됩니다.
"""

import sys
import os

def setup_refsplat_paths():
    """RefSplat 프로젝트에 필요한 경로들을 sys.path에 추가"""
    # 현재 스크립트의 디렉토리 (프로젝트 루트)
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # 서브모듈 경로들
    submodule_paths = [
        os.path.join(project_root, 'submodules', 'simple-knn'),
        os.path.join(project_root, 'submodules', 'langsplat-rasterization'),
    ]
    
    # 경로 추가
    for path in submodule_paths:
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)
            print(f"Added to path: {path}")
    
    return True

# 자동으로 경로 설정
if __name__ == "__main__":
    setup_refsplat_paths()
    print("✅ RefSplat 경로 설정 완료!")
else:
    # 모듈로 import될 때도 자동 실행
    setup_refsplat_paths()
