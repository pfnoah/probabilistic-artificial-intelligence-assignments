"""Solution."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
# import additional ...
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern,RBF,DotProduct,WhiteKernel,ConstantKernel
import matplotlib.pyplot as plt
from matplotlib import cm
import math

# global variables
DOMAIN = np.array([[0, 10]])  # restrict \theta in [0, 10]
SAFETY_THRESHOLD = 4  # threshold, upper bound of SA


# TODO: implement a self-contained solution in the BO_algo class.
# NOTE: main() is not called by the checker.
class BO_algo():
    def __init__(self):
        """Initializes the algorithm with a parameter configuration."""
        # TODO: Define all relevant class members for your BO algorithm here.        
        
        self.X = np.array([])  # Observed points
        self.y_f = np.array([])  # Observed logP values
        self.y_v = np.array([])  # Observed SA values

        # Parameters for acquisition function
        self.iteration = 0 # Bayes optimization counter
        self.acquisition_fun_type = 1  # Set acquisition function type [EI=0, UCB=1]
        self.ucb_const = 8 # beta for ucb -> the higher the more exploration and less exploitation
        self.acquisition_constraint_type = 0 # Set constraint type [lagrange=0, hard=1]
        self.lagrange_multiplier = 1000 # Adjust this multiplier to control constraint violation penalty -> higher more sensitive to safety
        
        self.unsafe_evals = 0
        self.unsafe_evals_right = False # indicate if unsafe eval was on the right of X0
        self.unsafe_evals_left = False  # indicate if unsafe eval was on the left of X0

        length_scale_f = 10 # to be tuned: choose 10, 1 or 0.5
        length_scale_v = 0.5 # to be tuned: choose 10, 1 or 0.5
        nu_set = 2.5 # fixed from task description
        
        self.f_kernel = Matern(nu=nu_set, length_scale=length_scale_f) + WhiteKernel(noise_level=0.15**2)
        self.v_kernel = DotProduct(sigma_0=np.sqrt(4)) + Matern(nu=nu_set, length_scale=length_scale_v) + WhiteKernel(noise_level=0.0001**2)

        # fix kernel state for better debugging
        self.gp_f = GaussianProcessRegressor(kernel=self.f_kernel, n_restarts_optimizer=9, random_state = 420)
        self.gp_v = GaussianProcessRegressor(kernel=self.v_kernel, n_restarts_optimizer=9, random_state = 420)


    def next_recommendation(self):
        """
        Recommend the next input to sample.

        Returns
        -------
        recommendation: float
            the next point to evaluate
        """
        # TODO: Implement the function which recommends the next point to query
        # using functions f and v.
        # In implementing this function, you may use
        # optimize_acquisition_function() defined below.
        
        x_next = self.optimize_acquisition_function()
        
        # if to many unsafe evals occured -> just sample random
        if self.unsafe_evals > 2:
            x_next = np.random.uniform(0, 10)
        
        return np.array([[x_next]])  # Reshape x_next into a 2D array with shape (1, 1)
    
    def predict(self, x):
        # TODO: Implement Gaussian process regression to predict logP values and SA values for a given x.
        # This involves updating the mean and variance predictions based on your observed data.
        # You can use a library like scikit-learn for Gaussian process regression.
        # Return the mean and standard deviation predictions.
        # Example (using scikit-learn):
        # mean, std = self.gp.predict(x, return_std=True)

        mean_f, std_f = self.gp_f.predict(x, return_std=True)
        mean_v, std_v  = self.gp_v.predict(x, return_std=True)

        return mean_f, std_f, mean_v, std_v
    
    def optimize_acquisition_function(self):
        """Optimizes the acquisition function defined below (DO NOT MODIFY).

        Returns
        -------
        x_opt: float
            the point that maximizes the acquisition function, where
            x_opt in range of DOMAIN
        """

        def objective(x):
            return -self.acquisition_function(x)

        f_values = []
        x_values = []

        # Restarts the optimization 20 times and pick best solution
        for _ in range(20):
            x0 = DOMAIN[:, 0] + (DOMAIN[:, 1] - DOMAIN[:, 0]) * \
                 np.random.rand(DOMAIN.shape[0])
            result = fmin_l_bfgs_b(objective, x0=x0, bounds=DOMAIN,
                                   approx_grad=True)
            x_values.append(np.clip(result[0], *DOMAIN[0]))
            f_values.append(-result[1])

        ind = np.argmax(f_values)
        x_opt = x_values[ind].item()

        return x_opt

    def acquisition_function(self, x: np.ndarray):
        """Compute the acquisition function for x.

        Parameters
        ----------
        x: np.ndarray
            x in domain of f, has shape (N, 1)

        Returns
        ------
        af_value: np.ndarray
            shape (N, 1)
            Value of the acquisition function at x
        """

        x = np.atleast_2d(x)

        # predict gps for current datapoint
        mean_f, std_f, mean_v, std_v = self.predict(x)
        max_f = max(self.y_f)
        if self.acquisition_fun_type == 0: # Set acquisition function type [EI=0, UCB=1]   
            z_objective = (mean_f - max_f) / std_f
            aqc_objective = (mean_f - max_f) * norm.cdf(z_objective) + std_f * norm.pdf(z_objective)
        # Upper Bound
        elif self.acquisition_fun_type == 1: # Set acquisition function type [EI=0, UCB=1]
            beta = self.ucb_const / np.sqrt(self.iteration)
            aqc_objective = mean_f + beta * std_f
        
        if self.acquisition_constraint_type == 0:
            constraint_term = self.lagrange_multiplier * max(mean_v+3*std_v, 0)
        elif self.acquisition_constraint_type == 1:
            constraint_term = 0
            if (mean_v+2*std_v > SAFETY_THRESHOLD): #95-percentile
                constraint_term = 10
        
        # uncertainty of v
        v_uncertainty = 0
        if self.iteration < 10:
            v_uncertainty = 2*std_v
        else:
            v_uncertainty = 2*std_v

        # if one unsafe evaluaton occured -> damage control and just evaluate in oposite direction of invalid point
        direction = 0
        if self.unsafe_evals_right:
            if x > self.X[0]:
                direction = 5*abs(x-self.X[0])
                v_uncertainty = 2*std_v
        elif self.unsafe_evals_left:
            if x < self.X[0]:
                direction = 5*abs(x-self.X[0])
                v_uncertainty = 2*std_v
        out = aqc_objective - constraint_term - v_uncertainty - direction
        return out[0]
    
    def add_data_point(self, x: float, f: float, v: float):
        """
        Add data points to the model.

        Parameters
        ----------
        x: float
            structural features
        f: float
            logP obj func
        v: float
            SA constraint func
        """
        # TODO: Add the observed data {x, f, v} to your model.
        
        # Increase bayes optimization counter
        self.iteration += 1

        # add data to arrays
        self.X = np.append(self.X, [x])
        self.y_f = np.append(self.y_f, [f])
        self.y_v = np.append(self.y_v, [v])

        # refit gp models
        self.gp_f.fit(self.X.reshape(-1, 1), self.y_f.reshape(-1, 1))
        self.gp_v.fit(self.X.reshape(-1, 1), self.y_v.reshape(-1, 1))
        
        # check if unsafe occured and determine side
        if v > SAFETY_THRESHOLD:
            self.unsafe_evals += 1
            if (x > self.X[0]):
                self.unsafe_evals_right = True
            else:
                self.unsafe_evals_left = True

    def get_solution(self):
        """
        Return x_opt that is believed to be the maximizer of f.

        Returns
        -------
        solution: float
            the optimal solution of the problem
        """
        # TODO: Return your predicted safe optimum of f.

        # use best observed point
        x_domain_valid_sampled = np.array([])   
        y_f_valid = np.array([])
        for index, x in enumerate(self.X):
            if self.y_v[index] < SAFETY_THRESHOLD:
                x_domain_valid_sampled = np.append(x_domain_valid_sampled, x)
                y_f_valid = np.append(y_f_valid, self.y_f[index])
        index = np.argmax(y_f_valid)
        out = x_domain_valid_sampled[index]
        
        # check if to close to initial point
        if (np.abs(self.X[0] - out) < 0.1):
            f_1 = self.gp_f.predict(np.array([[out + 0.11]]))
            f_2 = self.gp_f.predict(np.array([[out - 0.11]]))
            v_1 = self.gp_v.predict(np.array([[out + 0.11]]))
            v_2 = self.gp_v.predict(np.array([[out - 0.11]]))
            if v_2 < SAFETY_THRESHOLD and v_1 < SAFETY_THRESHOLD:
                if f_1 > f_2 or self.X[0] < 0.11:
                    out = min(out + 0.11, 10)
                else:
                    out = max(out - 0.11, 0)
            elif v_2 < SAFETY_THRESHOLD or self.X[0] > 8.99:
                out = max(out - 0.11, 0)
            elif v_1 < SAFETY_THRESHOLD:
                out = min(out + 0.11, 10)
        print("------------------",
              "\n Sol:", out,
              "\n X0:", self.X[0])
        return out

    def plot(self, plot_recommendation: bool = True, plot_solution: bool = False):
        """
        Plot objective and constraint posterior for debugging (OPTIONAL).
        Parameters
        ----------
        plot_recommendation: bool
            Plots the recommended point if True.
        """
        plt.figure(figsize=(10, 6))

        x_domain = np.linspace(DOMAIN[0, 0], DOMAIN[0, 1], 1000)[:, None]
        mean_f, std_f, mean_v, std_v = self.predict(x_domain)
        x_next_recommendation = self.next_recommendation()
        x_believed_solution = self.get_solution()
        f_true = np.vectorize(f)(x_domain)
        v_true = np.vectorize(v)(x_domain)

        # Plot GP predictions for logP
        plt.subplot(1, 3, 1)
        plt.plot(x_domain, f_true, 'b', label='True logP')
        plt.plot(self.X[0], self.y_f[0], 'mo', markersize=10, label='Initial logP')
        plt.plot(self.X, self.y_f, 'ro', label='Observed logP')
        plt.plot(x_domain, mean_f, 'k', label='GP mean logP')
        plt.fill_between(x_domain[:, 0], mean_f - 1.96 * std_f, mean_f + 1.96 * std_f, alpha=0.2, color='k')
        if plot_recommendation:
            plt.plot(x_next_recommendation, f(x_next_recommendation), 'go', markersize=10, label='Recommendation')
        if plot_solution:
            plt.plot(x_believed_solution, f(x_believed_solution), 'go', markersize=10, label='Predicted Solution')
        plt.xlabel('X')
        plt.ylabel('logP -> f(x)')
        plt.title('GP Predictions for logP')
        plt.legend()

        # Plot GP predictions for SA
        plt.subplot(1, 3, 2)
        plt.plot(x_domain, v_true, 'b', label='True SA')
        plt.axhline(y = SAFETY_THRESHOLD, color = 'c', linestyle = '--', label='Threshold')
        plt.plot(self.X[0], self.y_v[0], 'mo', markersize=10, label='Initial SA')
        plt.plot(self.X, self.y_v, 'ro', label='Observed SA')
        plt.plot(x_domain, mean_v, 'k', label='GP mean SA')
        plt.fill_between(x_domain[:, 0], mean_v - 1.96 * std_v, mean_v + 1.96 * std_v, alpha=0.2, color='k')
        if plot_recommendation:
            plt.plot(x_next_recommendation, v(x_next_recommendation), 'go', markersize=10, label='Recommendation')
        if plot_solution:
            plt.plot(x_believed_solution, v(x_believed_solution), 'go', markersize=10, label='Predicted Solution')
        plt.xlabel('X')
        plt.ylabel('SA -> v(x)')
        plt.title('GP Predictions for SA')
        plt.legend()

        # Plot the acquisition function
        plt.subplot(1, 3, 3)
        acq_values = np.zeros(len(x_domain))
        for i, x_i in enumerate(x_domain):
            acq_values[i] = self.acquisition_function(x_i)
        plt.plot(x_domain, acq_values, 'm', label='Acquisition Function')
        plt.xlabel('X')
        plt.ylabel('Acquisition Value')
        plt.title('Acquisition Function')
        plt.legend()


# ---
# TOY PROBLEM. To check your code works as expected (ignored by checker).
# ---

def check_in_domain(x: float):
    """Validate input"""
    x = np.atleast_2d(x)
    return np.all(x >= DOMAIN[None, :, 0]) and np.all(x <= DOMAIN[None, :, 1])

def f(x: float):
    """Dummy logP objective"""
    mid_point = DOMAIN[:, 0] + 0.5 * (DOMAIN[:, 1] - DOMAIN[:, 0])
    return - np.linalg.norm(x - mid_point, 2)

def v(x: float):
    """Dummy SA"""
    return -2*math.cos((x-5)*0.5)+SAFETY_THRESHOLD

def get_initial_safe_point():
    """Return initial safe point"""
    
    x_domain = np.linspace(*DOMAIN[0], 4000)[:, None]
    c_val = np.vectorize(v)(x_domain)
    x_valid = x_domain[c_val < SAFETY_THRESHOLD]
    #np.random.seed(0)
    np.random.shuffle(x_valid)
    x_init = x_valid[0]
    
    return x_init

def main():
    """FOR ILLUSTRATION / TESTING ONLY (NOT CALLED BY CHECKER)."""
    # Init problem
    agent = BO_algo()

    # Add initial safe point
    x_init = get_initial_safe_point()
    obj_val = f(x_init)
    cost_val = v(x_init)

    x_init = 3.84596149
    obj_val = f(x_init)
    cost_val = v(x_init)

    agent.add_data_point(x_init, obj_val, cost_val)


    # Loop until budget is exhausted
    for j in range(20):
        
        
        # Plot current model step
        # print iteration
        print("Iteration: ", agent.iteration)
        if j != 0:
            plt.close()
        agent.plot()
        plt.show()
        plt.pause(1)
        

        # Get next recommendation
        x = agent.next_recommendation()
        # Check for valid shape
        assert x.shape == (1, DOMAIN.shape[0]), \
            f"The function next recommendation must return a numpy array of " \
            f"shape (1, {DOMAIN.shape[0]})"

        # Obtain objective and constraint observation
        # Add noise of measurements
        obj_val = f(x) + np.random.randn()*0.15
        cost_val = v(x) + np.random.randn()*0.0001
        agent.add_data_point(x, obj_val, cost_val)


    # Validate solution
    solution = agent.get_solution()
    assert check_in_domain(solution), \
        f'The function get solution must return a point within the' \
        f'DOMAIN, {solution} returned instead'

    # Compute regret
    regret = (0 - f(solution))

    # Plot and print solution
    agent.plot(False,True)
    plt.draw()
    plt.show()

    print(f'Optimal value: 0\nProposed solution {solution}\nSolution value '
          f'{f(solution)}\nRegret {regret}\nUnsafe-evals TODO\n')

if __name__ == "__main__":
    main()
