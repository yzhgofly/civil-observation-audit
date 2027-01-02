from guard_train import run,groups,scores,np
# Frozen by run 53242205484. Ordered dense clean/dense fines/medium clean/medium fines
new=[2,3,2,2]
old=[1,3,2,2]
def check():
    results=[]
    for i,X in enumerate(run([4,5])):
        j=i//2
        y=scores(X)
        selected=[0,2,old[j],new[j],1+np.argmin(y[1:])]
        results.append(y[selected])
        print('LIQ blind',groups[j],4+i%2,'choices',selected,'score',y[selected].round(5).tolist(),'guard_minus_mid',round(float(y[new[j]]-y[2]),6))
        if j<=1:
            print('LIQ phase',groups[j],4+i%2,[scores(x[None,:,:]).round(3).tolist() for x in X])
    R=np.array(results)
    print('LIQ summary',R.mean(0).round(6).tolist(),R.max(0).round(6).tolist())
    for index in [1,2]:
        D=R[:,index]-R[:,3]
        print('LIQ improvement',index,'win equal loss',int(sum(D>0)),int(sum(D==0)),int(sum(D<0)),'margin',int(sum(D>.2)),int(sum(D<-.2)))
if __name__=='__main__':check()
