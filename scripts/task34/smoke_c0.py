import tempfile
from pathlib import Path
from experiment import data,features
if __name__=="__main__":
    _,rows,_,views=data("asd")
    with tempfile.TemporaryDirectory() as tmp:
        x=features("asd","C0",rows[:4],views[:4],Path(tmp))
        assert x.shape==(4,116*256)
