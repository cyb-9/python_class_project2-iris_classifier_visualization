"""Plot the two-dimensional and three-dimensional classifier visualizations."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Two-dimensional decision regions
def plot_regions(ax, xx, yy, region, X, y):
    colors=["#4C78A8", "#F58518", "#54A24B"]
    cmap=ListedColormap(colors)

    ax.contourf(xx,yy,region,levels=[-0.5,0.5,1.5,2.5],cmap=cmap,alpha=0.28)

    class_names=["setosa","versicolor","virginica"]

    for class_id,class_name in enumerate(class_names):
        mask=y==class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            color=colors[class_id],
            edgecolor="none",
            s=35,
            label=class_name,
        )
    ax.set_xlim(xx.min(),xx.max())
    ax.set_ylim(yy.min(),yy.max())
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted class regions")
    ax.legend(title="Observed species")


# Class-probability maps
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    levels=np.linspace(0.0,1.0,11)

    for class_id,ax in enumerate(axes):
        contour=ax.contourf(xx,yy,probabilities[:,:,class_id],
                            levels=levels,cmap="viridis",vmin=0.0,vmax=1.0)
        colorbar=ax.figure.colorbar(contour,ax=ax,ticks=[0.0,0.25,0.5,0.75,1.0])

        colorbar.set_label(f"P({class_names[class_id]})")

        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_title(f"P({class_names[class_id]})")
        ax.set_xlim(xx.min(),xx.max())
        ax.set_ylim(yy.min(),yy.max())


# Three-dimensional binary decision plane
def plot_boundary_3d(ax, model, X, y):
    colors = {1: "#E69F00", 2: "#0072B2"}
    names = {1: "versicolor", 2: "virginica"}

    for class_id in model.classes_:
        mask=y==class_id
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            color=colors[class_id], edgecolor="white", linewidth=0.7,
            s=46, alpha=0.95, depthshade=False, label=names[class_id],
        )

    weights=model.coef_[0]
    bias=model.intercept_[0]

    x_values=np.linspace(X[:,0].min(),X[:,0].max(),35)
    y_values=np.linspace(X[:,1].min(),X[:,1].max(),35)
    plane_x,plane_y=np.meshgrid(x_values,y_values)

    plane_z = (
        -bias
        - weights[0]*plane_x
        - weights[1]*plane_y
    ) / weights[2]

    # Only show the part of the infinite plane inside the observed z range.
    z_min, z_max = X[:, 2].min(), X[:, 2].max()
    plane_z = np.ma.masked_outside(plane_z, z_min, z_max)

    ax.plot_surface(
        plane_x,
        plane_y,
        plane_z,
        color="#756F91",
        alpha=0.27,
        linewidth=0,
        antialiased=True,
        shade=False,
        label="P(virginica) = 0.5",
    )

    ax.set_xlim(X[:,0].min(),X[:, 0].max())
    ax.set_ylim(X[:,1].min(),X[:, 1].max())
    ax.set_zlim(X[:,2].min(),X[:, 2].max())

    ax.set_xlabel("Sepal width (cm)", labelpad=8)
    ax.set_ylabel("Petal length (cm)", labelpad=9)
    ax.set_zlabel("Petal width (cm)", labelpad=8)
    ax.set_title("3D logistic-regression decision boundary", pad=16)
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((1.0, 1.3, 1.0))
    ax.tick_params(labelsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96), framealpha=0.92)
        


# Three-dimensional probability field
def plot_probability_3d(ax, model, X, y):
    x_values=np.linspace(X[:,0].min(),X[:,0].max(),10)
    y_values=np.linspace(X[:,1].min(),X[:,1].max(),10)
    z_values=np.linspace(X[:,2].min(),X[:,2].max(),10)

    grid_x,grid_y,grid_z=np.meshgrid(
        x_values,
        y_values,
        z_values,
        indexing="ij",
    )

    probe_grid=np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])

    virginica_column=np.flatnonzero(model.classes_==2)[0]
    probabilities=model.predict_proba(probe_grid)[:,virginica_column]

    probability_points=ax.scatter(
        probe_grid[:,0],
        probe_grid[:,1],
        probe_grid[:,2],
        c=probabilities,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=14,
        alpha=0.32,
        edgecolors="none",
        depthshade=False,
    )

    marker_map={1:"o",2:"^"}
    name_map={1:"versicolor",2:"virginica"}
    class_colors={1:"#129F2CC1",2:"#EB4F3B"}

    for class_id in model.classes_:
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            marker=marker_map[1],
            facecolor=class_colors[class_id],
            edgecolor="black",
            linewidth=0.6,
            s=30,
            alpha=0.85,
            depthshade=False,
            label=f"Observed {name_map[class_id]}",
        )

    colorbar=ax.figure.colorbar(
        probability_points,
        ax=ax,
        pad=0.10,
        shrink=0.75,
    )
    colorbar.set_label("P(virginica)")
    colorbar.set_ticks([0.0,0.25,0.5,0.75,1.0])

    ax.set_xlabel("Sepal width (cm)", labelpad=8)
    ax.set_ylabel("Petal length (cm)", labelpad=9)
    ax.set_zlabel("Petal width (cm)", labelpad=8)
    ax.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax.set_title("Predicted virginica probability in feature space", pad=16)
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((1.0, 1.3, 1.0))
    ax.tick_params(labelsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96), framealpha=0.92)


# Held-out validation confusion matrices
def plot_validation_confusion_matrices(
    axes,
    y_val,
    predictions,
    class_names,
    model_names,
):
    n_classes = len(class_names)
    matrices = []

    for predicted in predictions:
        matrix = np.zeros((n_classes, n_classes), dtype=int)
        np.add.at(matrix, (y_val, predicted), 1)
        matrices.append(matrix)

    common_max = max(matrix.max() for matrix in matrices)
    images = []

    for ax, matrix, predicted, model_name in zip(
        axes, matrices, predictions, model_names
    ):
        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=common_max,
            interpolation="nearest",
        )
        images.append(image)

        row_totals = matrix.sum(axis=1, keepdims=True)
        percentages = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )

        for true_id in range(n_classes):
            for predicted_id in range(n_classes):
                count = matrix[true_id, predicted_id]
                percent = percentages[true_id, predicted_id]
                text_color = "white" if count > common_max / 2 else "#17324D"
                ax.text(
                    predicted_id,
                    true_id,
                    f"{count}\n{percent:.0%}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold" if true_id == predicted_id else "normal",
                    color=text_color,
                )

        accuracy = (predicted == y_val).mean()
        ax.set_title(f"{model_name}\nvalidation accuracy = {accuracy:.3f}", pad=12)
        ax.set_xlabel("Predicted species")
        ax.set_ylabel("True species")
        ax.set_xticks(range(n_classes), class_names, rotation=25, ha="right")
        ax.set_yticks(range(n_classes), class_names)
        ax.tick_params(length=0)

    colorbar = axes[0].figure.colorbar(
        images[-1],
        ax=axes,
        fraction=0.035,
        pad=0.04,
    )
    colorbar.set_label("Validation samples")
