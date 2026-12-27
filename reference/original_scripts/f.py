from fitlib import *
import sys
from sets_ import SETS
n,steps=sys.argv[1],int(sys.argv[2]);inp=sys.argv[3] if len(sys.argv)>3 else f'{n}_2.pkl'
o,p=pickle.load(open(inp,'rb'));t=time.time();o,q=fit(o,p,steps);pickle.dump((o,q),open(f'{n}_fit.pkl','wb'))
print(n,'sec',round(time.time()-t),'focal',np.asarray(q.camera.focal_length.value).reshape(-1,2)[:,0].round())
