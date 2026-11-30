"""Survey ROC and calibration figures from exported test probabilities."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve,roc_auc_score
from sklearn.calibration import calibration_curve

def make_figures(results):
    results=Path(results)
    predictions=pd.read_csv(results/'test_predictions.csv')
    models=[('logistic_regression','Logistic','#0072B2','-'),('random_forest','Random forest','#D55E00','--'),('hist_gradient_boosting','Hist. boosting','#009E73','-.')]
    with plt.rc_context({'font.size':9.5,'axes.labelsize':9.5,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.linewidth':.7}):
        for kind in ['roc','calibration']:
            fig,ax=plt.subplots(figsize=(3.25,3.2))
            for key,label,color,style in models:
                prob=predictions[key]
                if kind=='roc':
                    x,y,_=roc_curve(predictions.y,prob)
                    label+=f' ({roc_auc_score(predictions.y,prob):.3f})'
                    ax.plot(x,y,label=label,color=color,linestyle=style,linewidth=1.2)
                else:
                    y,x=calibration_curve(predictions.y,prob,n_bins=8,strategy='quantile')
                    ax.plot(x,y,label=label,color=color,linestyle=style,marker='o',markersize=3,linewidth=1.2)
            ax.plot([0,1],[0,1],color='0.4',linestyle=':',linewidth=.8)
            ax.set(xlim=(0,1),ylim=(0,1))
            if kind=='roc': ax.set(xlabel='False positive rate',ylabel='True positive rate')
            else: ax.set(xlabel='Predicted probability',ylabel='Observed positive fraction')
            ax.legend(loc='lower right' if kind=='roc' else 'upper left',frameon=False,handlelength=1.5,borderaxespad=.3,labelspacing=.25)
            fig.tight_layout(pad=.6)
            fig.savefig(results/(kind+'.png'),dpi=400)
            plt.close(fig)

if __name__=='__main__': make_figures(Path(__file__).resolve().parent/'nhanes_results')
