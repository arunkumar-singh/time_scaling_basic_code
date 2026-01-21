
import numpy as np
import jax.numpy as jnp
import jaxopt 
from jaxopt import OSQP
from functools import partial
from jax import jit, vmap

class time_scale_opt():
	
	def __init__(self, P, Pdot, Pddot, v_max):
		
		super(time_scale_opt, self).__init__()
		
		# P Matrices
		self.P = P
		self.Pdot = Pdot
		self.Pddot = Pddot
		self.v_max = v_max
		self.weight_smoothness = 0.0011
		self.weight_time = 1.0
		self.num = 50
		self.nvar = jnp.shape(P)[1]
		self.u = 0.1
		self.compute_scaled_vel_uniform_batch = vmap(self.compute_scaled_vel_uniform, in_axes = (None, 0, 0 )  )

		
		
	@partial(jit, static_argnums=(0,))
	def compute_time_scale(self, s_max):

		A_eq = jnp.vstack(( self.P[0], self.P[-1]  ))
		b_eq = jnp.zeros(2)

		A_ineq = self.P 
		b_ineq = jnp.log(s_max)

		qp = OSQP()

		Q = self.weight_smoothness*jnp.dot(self.Pddot.T, self.Pddot)+self.weight_time*jnp.dot(self.P.T, self.P)+0.001*jnp.identity(self.nvar)
		q = -self.weight_time*jnp.dot(self.P.T, jnp.log(s_max))

		# Run solver
		sol = qp.run(
			params_obj=(Q, q),      # Tuple of (Matrix, Vector) for objective
			params_eq=(A_eq, b_eq),       # Tuple of (Matrix, Vector) for equality constraints
			params_ineq=(A_ineq, b_ineq)      # Tuple of (Matrix, Vector) for inequality constraints
		).params

		return sol.primal
	
	
	@partial(jit, static_argnums=(0,))
	def compute_scaled_vel(self, time_scale, vx_data, vy_data):

		dt_vec = self.u/time_scale

		t_vec = jnp.cumsum(dt_vec)
		print(jnp.shape(t_vec))

		scaled_vx = vx_data*time_scale 
		scaled_vy = vy_data*time_scale 

		return t_vec, scaled_vx, scaled_vy
	
	def compute_scaled_vel_uniform(self, t_vec, scaled_vx, scaled_vy):


		t_fin_scaled = t_vec[-1]
		t_vec_uniform = jnp.linspace(0, t_fin_scaled, int(t_fin_scaled/self.u))


		scaled_vx_uniform = jnp.interp(t_vec_uniform, t_vec, scaled_vx)
		scaled_vy_uniform = jnp.interp(t_vec_uniform, t_vec, scaled_vy)

		return scaled_vx_uniform, scaled_vy_uniform
		
		


		


	


