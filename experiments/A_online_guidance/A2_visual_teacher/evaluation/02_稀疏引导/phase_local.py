from pathlib import Path
import request_local as req
from phase_rule import install
install()
req.WORK=req.WORK/'stage'
req.main()
