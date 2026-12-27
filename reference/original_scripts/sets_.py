v=lambda *a:[f'v{i:03d}' for i in a]
SETS={'stills':['front','side'],'early':v(0,50,75,90,105),'late':v(150,165,185,210,239),'all':['front','side']+v(75,90,105,120,135,150,165,185,210)}
