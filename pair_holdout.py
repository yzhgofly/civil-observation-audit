from guard_train import groups,run,np
for i,X in enumerate(run([4,5])):
    scores=[]
    for j in (1,2,3):
        # With two internal gauges, only one remains unobserved. Evaluate all layouts.
        residual=abs(X[:,:,j]-.5*(X[:,:,j-1]+X[:,:,j+1]))
        scores.append(float(residual.mean(1).max()))
    print("LIQ pairs",groups[i//2],4+i%2,np.round(scores,5).tolist(),flush=True)
    if i==0:all_scores=[]
    all_scores.append(scores)
print('LIQ averages',np.round(np.mean(all_scores,axis=0),5).tolist(),np.round(np.max(all_scores,axis=0),5).tolist())
