"""Solution."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, Matern, DotProduct as LinearKernel, WhiteKernel
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# global variables
DOMAIN = np.array([[0, 10]])  # restrict \theta in [0, 10]
SAFETY_THRESHOLD = 4  # threshold, upper bound of SA
aq_func = 'ub' #set the aqcuisition function pi, ei, ub


# TODO: implement a self-contained solution in the BO_algo class.
# NOTE: main() is not called by the checker.
class BO_algo():
    def __init__(self):
        """Initializes the algorithm with a parameter configuration."""
        # TODO: Define all relevant class members for your BO algorithm here.        
        self.x_observed = np.array([])
        self.f_observed = np.array([])
        self.v_observed = np.array([])

        self.iteration = 0

        
        self.f_kernel = Matern(nu=2.5, length_scale=10) + WhiteKernel(noise_level=0.15**2)
        self.f_model = GaussianProcessRegressor(kernel=self.f_kernel, n_restarts_optimizer=9)

        self.v_kernel = LinearKernel(sigma_0=np.sqrt(4)) + Matern(nu=2.5, length_scale=0.5) + WhiteKernel(noise_level=0.0001**2)
        self.v_model = GaussianProcessRegressor(kernel=self.v_kernel, n_restarts_optimizer=9)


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
        return np.array([[x_next]])  # Reshape x_next into a 2D array with shape (1, 1)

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
        lambda_factor = 1
        # TODO: Implement the acquisition function you want to optimize.
        #raise NotImplementedError
        mu_f, sigma_f = self.f_model.predict(x, return_std=True)
        mu_v, sigma_v = self.v_model.predict(x, return_std=True)
        
        # probability_of_improvement
        if(aq_func == 'pi'):
            xi = 0.01
            mu_sample_opt = np.max(self.f_model.predict(self.x_observed.reshape(-1, 1)))

            # Apply the formula max(f(x) - λ max(v(x), 0))
            penalty = np.maximum(mu_v, 0) * lambda_factor
            adjusted_mu = mu_f - penalty

            # Calculate Probability of Improvement
            with np.errstate(divide='warn'):
                Z = (adjusted_mu - mu_sample_opt - xi) / sigma_f
                pi = norm.cdf(Z)

            return pi

        #expected Improvement
        if(aq_func == 'ei'):            
                       
            with np.errstate(divide='warn'):
                improvement = mu_f - np.max(self.f_model.predict(self.x_observed.reshape(-1, 1)))
                Z = improvement / sigma_f
                ei = improvement * norm.cdf(Z) + sigma_f * norm.pdf(Z)
                ei[sigma_f == 0.0] = 0.0
                penalty = np.maximum(mu_v, 0) * lambda_factor
                ei -= penalty

            return ei
    
        # Upper Bound
        if aq_func == 'ub':
            kappa = 0.5  # Exploration-exploitation trade-off parameter
            kappa = 8
            kappa /= self.iteration
            lambda_factor = 10000
            ucb = mu_f + kappa * sigma_f
            # Penalize points predicted to violate the safety constraint
            penalty = np.maximum(mu_v + 3*sigma_v, 0) * lambda_factor
            adjusted_ucb = ucb - penalty - sigma_v*2
            return adjusted_ucb
            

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
        self.iteration += 1
        self.x_observed = np.append(self.x_observed, [x])
        self.f_observed = np.append(self.f_observed, [f])
        self.v_observed = np.append(self.v_observed, [v])

        self.f_model.fit(self.x_observed.reshape(-1, 1), self.f_observed.reshape(-1, 1))
        self.v_model.fit(self.x_observed.reshape(-1, 1), self.v_observed.reshape(-1, 1))

    def get_solution(self):
        """
        Return x_opt that is believed to be the maximizer of f.

        Returns
        -------
        solution: float
            the optimal solution of the problem
        """
        # TODO: Return your predicted safe optimum of f.

        x_domain_valid_sampled = np.array([])   
        y_f_valid = np.array([])
        for i in range(len(self.x_observed)):
            if self.v_observed[i] < SAFETY_THRESHOLD:
                x_domain_valid_sampled = np.append(x_domain_valid_sampled, self.x_observed[i])
                y_f_valid = np.append(y_f_valid, self.f_observed[i])
        index = np.argmax(y_f_valid)
        out = x_domain_valid_sampled[index]
        print("X0:", np.around(self.x_observed[0], 4), "\n Sol", np.around(out, 4))
        if (np.abs(self.x_observed[0] - out) < 0.1):
            f_1, fs_1 = self.f_model.predict(self.x_observed[0] + 0.1, return_std=True)
            f_2, fs_2 = self.f_model.predict(self.x_observed[0] - 0.1, return_std=True)
            v_1, vs_1 = self.v_model.predict(self.x_observed[0] + 0.1, return_std=True)
            v_2, vs_2 = self.v_model.predict(self.x_observed[0] - 0.1, return_std=True)
            if v_2 < SAFETY_THRESHOLD and v_1 < SAFETY_THRESHOLD:
                if f_1 > f_2:
                    out = self.x_observed[0] + 0.1
                else:
                    out = self.x_observed[0] - 0.1
            elif v_2 < SAFETY_THRESHOLD:
                out = self.x_observed[0] - 0.1
            elif v_1 < SAFETY_THRESHOLD:
                out = self.x_observed[0] + 0.1
            """
            if len(x_domain_valid_sampled) > 2:
                print("test1")
                x_domain_valid_sampled = np.delete(x_domain_valid_sampled, index)
                y_f_valid = np.delete(y_f_valid, index)
                index = np.argmax(y_f_valid)
                out_check = x_domain_valid_sampled[index]
                if self.x_observed[0] < out_check:
                    out = min(self.x_observed[0] + 0.1, 10)
                else:
                    out = max(self.x_observed[0] - 0.1, 0)
            else:
                print("test2")
                out = min(self.x_observed[0] + 0.1, 10)
            """
        print(out)
        # get x from the explored points where f(x) (explored) is max
        return out
        max_index = np.argmax(self.f_observed)
        return self.x_observed[max_index]

    def plot(self, plot_recommendation: bool = True):
        """Plot objective and constraint posterior for debugging (OPTIONAL).

        Parameters
        ----------
        plot_recommendation: bool
            Plots the recommended point if True.
        """
        pass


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
    return 2.0


def get_initial_safe_point():
    """Return initial safe point"""
    x_domain = np.linspace(*DOMAIN[0], 4000)[:, None]
    c_val = np.vectorize(v)(x_domain)
    x_valid = x_domain[c_val < SAFETY_THRESHOLD]
    np.random.seed(0)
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
    agent.add_data_point(x_init, obj_val, cost_val)

    # Loop until budget is exhausted
    for j in range(20):
        # Get next recommendation
        x = agent.next_recommendation()

        # Check for valid shape
        assert x.shape == (1, DOMAIN.shape[0]), \
            f"The function next recommendation must return a numpy array of " \
            f"shape (1, {DOMAIN.shape[0]})"

        # Obtain objective and constraint observation
        obj_val = f(x) + np.random.randn()
        cost_val = v(x) + np.random.randn()
        agent.add_data_point(x, obj_val, cost_val)

    # Validate solution
    solution = agent.get_solution()
    assert check_in_domain(solution), \
        f'The function get solution must return a point within the' \
        f'DOMAIN, {solution} returned instead'

    # Compute regret
    regret = (0 - f(solution))

    print(f'Optimal value: 0\nProposed solution {solution}\nSolution value '
          f'{f(solution)}\nRegret {regret}\nUnsafe-evals TODO\n')


if __name__ == "__main__":
    main()