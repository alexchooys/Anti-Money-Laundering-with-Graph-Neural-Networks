"""Launch the included CPU demo from any working directory."""
from pathlib import Path
import os
import uvicorn
if __name__=='__main__':
 os.chdir(Path(__file__).resolve().parent)
 print('Open http://127.0.0.1:8000 — research prototype; human review only.')
 uvicorn.run('ui.app:app',host='127.0.0.1',port=8000)
