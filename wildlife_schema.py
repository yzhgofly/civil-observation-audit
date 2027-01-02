from wildlife_inventory import get
z=get()
print('LIQ list',[s for s in z.namelist() if not any(q in s for q in ['CPD/','Dissipation/'])][:45])
for s in ['Imperial/CPD/IMC032.CPD','Imperial/Dissipation/imc032_1.60.txt']:
    r=z.read(s).decode('latin1')
    print('LIQ header',s,len(r.splitlines()),[t[:125] for t in r.splitlines()[:18] if t.strip() and not t.strip()[0].isdigit()])
    print('LIQ counts',[(len(r.splitlines()[i]),len(r.splitlines()[i].split())) for i in [0,1,5,10,15,-2]])
