import sys,os
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from wind_fault.cli import main
if __name__=="__main__":
    main(["--n","20000","--out","results"])
