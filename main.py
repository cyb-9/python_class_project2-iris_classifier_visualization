"""Train Iris classifiers and generate the project visualizations."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from tasks import (
    plot_regions,
    plot_probabilities,
    plot_boundary_3d,
    plot_probability_3d,
    plot_validation_confusion_matrices,
)


PROJECT_ROOT = Path(__file__).resolve().parent
IRIS_DATA_PATH = PROJECT_ROOT / "data" / "iris.csv"
CLASS_NAMES = np.array(["setosa", "versicolor", "virginica"])


def load_local_iris(path=IRIS_DATA_PATH):
    """Load the repository's copy of scikit-learn's Iris CSV file."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, :4], data[:, 4].astype(int)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=Path("outputs"));ap.add_argument("--completed",action="store_true");args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    features,y=load_local_iris();X=features[:,2:4]
    train,val=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42)
    scaler=StandardScaler().fit(X[train])
    xx,yy=np.meshgrid(np.linspace(.6,7.3,160),np.linspace(-.1,2.8,120))
    grid=np.c_[xx.ravel(),yy.ravel()]
    todo=0
    jobs=[]
    validation_predictions=[]
    model_names=[]
    for name,model in [("logistic",LogisticRegression(max_iter=500)),("forest",RandomForestClassifier(n_estimators=100,random_state=42))]:
        model.fit(scaler.transform(X[train]),y[train])
        p=model.predict_proba(scaler.transform(grid))
        region=model.classes_[p.argmax(1)].reshape(xx.shape)
        val_probabilities=model.predict_proba(scaler.transform(X[val]))
        val_predictions=model.classes_[val_probabilities.argmax(1)]
        val_accuracy=(val_predictions==y[val]).mean()
        print(name,"validation accuracy",val_accuracy)
        validation_predictions.append(val_predictions)
        model_names.append("Logistic regression" if name=="logistic" else "Random forest")
        jobs.extend([(name+"_regions",lambda ax,r=region:plot_regions(ax,xx,yy,r,X,y),"2d"),
                     (name+"_probabilities",lambda axes,p=p:plot_probabilities(axes,xx,yy,p.reshape(*xx.shape,-1),CLASS_NAMES),"panels")])
    mask=y>0;X3=features[mask][:,[1,2,3]];y3=y[mask]
    model3=LogisticRegression(max_iter=1000).fit(X3,y3)
    jobs.extend([("boundary_3d",lambda ax:plot_boundary_3d(ax,model3,X3,y3),"3d"),
                 ("probability_3d",lambda ax:plot_probability_3d(ax,model3,X3,y3),"3d"),
                 ("validation_confusion_matrices",lambda axes:plot_validation_confusion_matrices(
                     axes,y[val],validation_predictions,CLASS_NAMES,model_names),
                     "comparison")])
    for name,draw,kind in jobs:
        if kind=="panels":fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        elif kind=="comparison":fig,ax=plt.subplots(1,2,figsize=(11,4.8),sharex=True,sharey=True,layout="constrained")
        elif kind=="3d":fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(projection="3d")
        else:fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
        try:draw(ax);fig.savefig(args.out/(name+".png"),dpi=160);print("SAVED",name)
        except NotImplementedError as exc:todo+=1;print("TODO",exc)
        finally:plt.close(fig)
    print("Unfinished plotting calls:",todo)
    raise SystemExit(1 if args.completed and todo else 0)

if __name__=="__main__":main()
