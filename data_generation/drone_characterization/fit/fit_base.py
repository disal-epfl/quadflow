import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from scipy.optimize import curve_fit
from abc import abstractmethod

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())
from data_generation.drone_characterization.utilities.functions_polynomial import (
    poly0,
    poly1,
    poly1_bias000,
    poly1_bias025,
    poly1_bias050,
    poly1_bias689,
    poly2_bias000,
    poly2_quad,
    poly2_sqrt,
)





class FitBase:

    def __init__(
        self,
        fit_func,
        plot_title: str = None,
        plot_x_label: str = None,
        plot_y_label: str = None,
        plot_label_data: str = None,
        plot_color: str = 'tab:blue',
        plot_x_lims: Tuple[float, float] = None,
        plot_y_lims: Tuple[float, float] = None,
        plot_mapping_fct = None,
        plot_mapping_fct_inv = None,
        plot_second_y_label: str = None,
    ):
        # Fitting attributes set in child classes
        self.params = None
        self.r_squared = None
        self.x_vals = None
        self.y_vals = None
        self.y_stds = None
        self.y_lows = None
        self.y_highs = None

        # Fit parameters
        self.fit_func = fit_func

        # Plotting parameters
        self.title = plot_title
        self.x_label = plot_x_label
        self.y_label = plot_y_label
        self.label_data = plot_label_data
        self.color = plot_color
        self.x_lims = plot_x_lims
        self.y_lims = plot_y_lims
        self.mapping_fct = plot_mapping_fct
        self.mapping_fct_inv = plot_mapping_fct_inv
        self.second_y_label = plot_second_y_label

    @abstractmethod
    def load_data(
        self,
        data_dir: str,
        files: List[str],
    )-> Tuple[np.ndarray, np.ndarray]:
        """
        Load the data from files.
        Args:
            data_dir (str): directory containing the data files
            files (List[str]): list of data files
        Returns:
            x_vals (np.ndarray): x data
            y_vals (np.ndarray): y data
        """
        pass

    def predict(
        self,
        x_vals: np.ndarray,
    ):
        """
        Predict y values using the fitted parameters.
        Args:
            x_vals (np.array): x data (N,)
        Returns:
            y_preds (np.array): predicted y data (N,)
        """
        if self.params is None:
            raise ValueError("Fit parameters are not set. Please fit the data first.")
        y_preds = self.fit_func(x_vals, *self.params)
        return y_preds

    def fit_params(
        self,
        x_vals: np.ndarray,
        y_vals: np.ndarray,
    ):
        """
        Fit the data to obtain parameters.
        Args:
            x_vals (np.array): x data (N,)
            y_vals (np.array): y data (N,)
        Returns:
            params (list): fitted parameters
            r_squared (float): R-squared value of the fit
        """
        params, _ = curve_fit(
            f=self.fit_func, 
            xdata=x_vals,
            ydata=y_vals,
        )
        r_squared = self._compute_r_squared(
            y_true=y_vals,
            y_pred=self.fit_func(x_vals, *params),
        )

        return params, r_squared
    
    def plot(
        self,
        ax: plt.Axes,
        N_points: int = 100,
        plot_std: bool = True,
        plot_percentiles: bool = False,
    ):
        """
        Plot the experimental data and the fitted function.
        Args:
            ax (plt.Axes): matplotlib axes to plot on
            N_points (int): number of points to plot the fit function
            plot_std (bool): whether to plot standard deviation error bars
            plot_percentiles (bool): whether to plot percentile error bars
        """
        x_fit = np.linspace(np.min(self.x_vals), np.max(self.x_vals), N_points)
        y_fit = self.predict(
            x_vals=x_fit,
        )

        label_fit = None
        if self.fit_func == poly0:
            label_fit = f'Fit: {self.params[0]:.3e}'
        elif self.fit_func == poly1_bias000:
            label_fit = f'Fit: {self.params[0]:.3g}*x \n(R²={self.r_squared:.3f})'
        elif self.fit_func == poly1_bias050:
            label_fit = f'Fit: {self.params[0]:.3e}*x + 0.5 \n(R^2={self.r_squared:.3f})'
        elif self.fit_func == poly1_bias025:
            label_fit = f'Fit: {self.params[0]:.3e}*x + 0.25 \n(R^2={self.r_squared:.3f})'
        elif self.fit_func == poly1:
            label_fit = f'Fit: {self.params[0]:.3e}*x + {self.params[1]:.3e} \n(R^2={self.r_squared:.3f})'
        elif self.fit_func == poly1_bias689:
            label_fit = f'(R\u00b2={self.r_squared:.3f}) Fit: {self.params[0]:.3e}*x + 0.6893'
        elif self.fit_func == poly2_bias000:
            label_fit = f'Fit: {self.params[0]:.3e}*x^2 + {self.params[1]:.3e}*x \n(R^2={self.r_squared:.3f})'
        elif self.fit_func == poly2_quad:
            label_fit = f'Fit: {self.params[0]:.3e}*x^2 \n(R^2={self.r_squared:.3f})'
        elif self.fit_func == poly2_sqrt:
            label_fit = f'Fit: {self.params[0]:.3e}*sqrt(x) \n(R^2={self.r_squared:.3f})'

        if self.y_stds is not None and plot_std:
            ax.errorbar(
                self.x_vals,
                self.y_vals,
                yerr=self.y_stds,
                fmt='o',
                label=self.label_data,
                color=self.color,
                capsize=5,
            )
        elif self.y_lows is not None and self.y_highs is not None and plot_percentiles:
            ax.fill_between(
                self.x_vals,
                self.y_lows,
                self.y_highs,
                alpha=0.2,
                color=self.color,
                label='90% interval',
            )
            ax.plot(self.x_vals, self.y_vals, 'o', color=self.color, label=self.label_data)
        else:
            ax.scatter(self.x_vals, self.y_vals, label=self.label_data, color=self.color)
        ax.plot(x_fit, y_fit, label=label_fit, color=self.color, linestyle='--')

        if self.title is not None:
            ax.set_title(self.title)
        if self.x_label is not None:
            ax.set_xlabel(self.x_label)
        if self.y_label is not None:
            ax.set_ylabel(self.y_label)
        if self.label_data is not None or self.fit_func is not None:
            ax.legend()
        if self.x_lims is not None:
            ax.set_xlim(self.x_lims)
        if self.y_lims is not None:
            ax.set_ylim(self.y_lims)
        ax.grid()

        if self.mapping_fct is not None and self.mapping_fct_inv is not None:
            self._plot_second_y_axis(ax)

    @staticmethod
    def _compute_r_squared(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    )-> float:
        """
        Compute the R-squared value between true and predicted values.
        
        Parameters:
            y_true: np.ndarray, true values
            y_pred: np.ndarray, predicted values
        
        Returns:
            r_squared: float, R-squared value
        """
        ss_res = np.sum((y_true - y_pred)**2)
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared
    
    def _plot_second_y_axis(
        self,
        ax: plt.Axes,
    ) -> plt.Axes:
        ax2 = ax.secondary_yaxis('right', functions=(self.mapping_fct, self.mapping_fct_inv))
        ax2.set_ylabel(self.second_y_label)
        return ax2